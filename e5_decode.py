#!/usr/bin/env python3
"""E5: whole-token batch-1 decode with our fused GEMV kernels vs the same loop on cuBLAS.

One decode loop (embedding, RMSNorm, fused QKV, RoPE, static KV cache, attention, fused gate+up, SiLU, down, final norm,
lm_head, greedy argmax, next token) is captured as ONE CUDA graph and replayed per token. Only the matrix products change
between backends:
  torch  : F.linear (cuBLAS) on BF16 weights                       <- the baseline, identical loop
  bf16   : our BF16 GEMV kernel
  fp8    : our FP8 W8A16 kernel   (row-wise scale)
  int4   : our INT4 W4A16 g128 kernel
  fq_fp8 / fq_int4 : same quantized weights dequantized to BF16 and run through cuBLAS (reference for checking, not timed)
  v2 library baselines (production calls, same loop, lm_head stays cuBLAS BF16):
  scaledmm_fp8 : W8A8 e4m3, per-tensor scales, dynamic activation quantization every call, torch._scaled_mm
  marlin_int4  : vLLM gptq_marlin_gemm, uint4b8, bf16 scale per group of 128
  tinygemm_int4: torch _weight_int4pack_mm, uint4 + bf16 scale and zero per group of 128
  v3: cutlass_fp8 : vLLM cutlass_scaled_mm W8A8, per-row weight scales, per-token dynamic activation quantization (run it in its own process)
      torch_pad2  : cuBLAS BF16 with the activation row padded to M=2 (cuBLAS picks a slower kernel at M=1 than at M=2 on some shapes)
      --head-kind fp8|int4|bf16 : lm_head kernel kind independent of the body (e.g. INT4 body + FP8 head)
By default lm_head stays BF16 (our BF16 kernel for bf16/fp8/int4); --quant-lm-head quantizes it too.

Checks before any timing (a backend that fails is not timed unless --time-anyway):
  1. torch backend logits vs the Hugging Face model's own logits, teacher-forced on the first --nchk tokens
  2. every kernel call of layer 0 and the head vs a fp32 reference from the same stored weights (harness gate 2e-2)
  3. quantized/bf16 kernels end-to-end vs the same weights run through cuBLAS (top-1 agreement, relative logit error)
Usage:  python e5_decode.py --selftest                       (CPU, mock kernels, tiny models; no GPU needed)
        python e5_decode.py --model meta-llama/Llama-3.1-8B --out e5_llama_gb10.json --tag gb10 [--tune] [--quant-lm-head]
        v2: --backends torch,bf16,fp8,int4,scaledmm_fp8,marlin_int4,tinygemm_int4 --ctx-list 128,512,2048,4096 --power
            (the baselines need vLLM for Marlin and the fused activation quantizer: run it in .venv-vllm)"""
import argparse, ctypes, gc, json, math, os, statistics, subprocess, sys, threading, time
from pathlib import Path
import torch
import torch.nn.functional as F

REPO = Path(os.environ.get("PAIA_REPO", Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "src"))
from paia_gemv.quant import quantize_fp8_rowwise, dequant_fp8, quantize_int4_g128, dequant_int4  # noqa: E402

DEFAULT_V = {"bf16": {"R": 2, "U": 4, "W": 4, "S": 0, "H": 1}, "fp8": {"R": 2, "U": 2, "W": 4, "S": 0, "H": 1},
             "int4": {"R": 4, "U": 2, "W": 4, "S": 0, "H": 1}}
TUNED_KEY = {"bf16": "shapes", "fp8": "fp8_shapes", "int4": "int4_shapes"}
KERNEL_KINDS = ("bf16", "fp8", "int4")
BASELINES = ("scaledmm_fp8", "marlin_int4", "tinygemm_int4", "cutlass_fp8")
GATE = 2e-2
FP8_MAX = 448.0
G = 128


def tuned_variant(kind, tag, N, K, variants):
    want, src = None, "default"
    f = REPO / "src" / "tuned" / f"{tag}.json"
    if tag and f.exists():
        e = json.load(open(f)).get(TUNED_KEY[kind], {}).get(f"{N}x{K}")
        if e:
            want, src = e["variant"], "tuned"
    want = want or DEFAULT_V[kind]
    for v in variants:
        if all(v[k] == want[k] for k in "RUWSH"):
            return v["id"], src
    return variants[0]["id"], "first"


class TorchLin:
    """cuBLAS (or CPU) F.linear on a stored matrix."""
    def __init__(self, W):
        self.W, self.N, self.K = W, W.shape[0], W.shape[1]
        self.nbytes, self.kind, self.variant, self.vsrc = W.numel() * W.element_size(), "torch", None, "-"

    def __call__(self, x):
        return F.linear(x, self.W)

    def deq(self):
        return self.W.float()


class OursLin:
    """One of our kernels on one matrix. Quantization uses src/paia_gemv/quant.py (the format the kernels read)."""
    def __init__(self, kind, W, lib, tag):
        assert W.dtype == torch.bfloat16 and W.is_contiguous()
        self.kind, self.lib = kind, lib
        self.N, self.K = W.shape
        self.y = torch.empty(1, self.N, dtype=torch.bfloat16, device=W.device)
        self.s = None
        if kind == "bf16":
            self.q, variants, self.nbytes = W, lib.variants, 2 * self.N * self.K
        elif kind == "fp8":
            q, s = quantize_fp8_rowwise(W.float())
            self.q, self.s, variants = q.contiguous(), s.contiguous(), lib.variants_fp8
            self.nbytes = self.N * self.K + 4 * self.N
        else:
            p, s = quantize_int4_g128(W.float())
            self.q, self.s, variants = p.contiguous(), s.contiguous(), lib.variants_int4
            self.nbytes = self.N * self.K // 2 + 2 * self.N * (self.K // 128)
        self.variants = variants
        self.variant, self.vsrc = tuned_variant(kind, tag, self.N, self.K, variants)

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() == self.K and x.data_ptr() % 16 == 0
        q, y, xp = self.q.data_ptr(), self.y.data_ptr(), x.data_ptr()
        if self.kind == "bf16":
            self.lib.bf16(q, xp, y, self.N, self.K, self.variant)
        elif self.kind == "fp8":
            self.lib.fp8(q, self.s.data_ptr(), xp, y, self.N, self.K, self.variant)
        else:
            self.lib.int4(q, self.s.data_ptr(), xp, y, self.N, self.K, self.variant)
        return self.y

    def deq(self):
        if self.kind == "bf16":
            return self.q.float()
        return dequant_fp8(self.q, self.s) if self.kind == "fp8" else dequant_int4(self.q, self.s)


def _pack4(q):
    """uint8 codes [N, K] (0..15) -> two per byte [N, K/2] (kept only for the reference check)."""
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def _unpack4(p):
    return torch.stack([p & 0xF, p >> 4], dim=-1).view(p.shape[0], -1)


class ScaledMMLin:
    """W8A8 as a serving stack runs it: weights e4m3 with ONE per-tensor scale, activation quantized per call (dynamic,
    per-tensor; vLLM's fused scaled_fp8_quant when vLLM is importable, torch ops otherwise), torch._scaled_mm (cuBLASLt).
    Same construction as bench/ops/lib_quant.py torch_scaled_mm_fp8_pt_full."""
    kind, variant, vsrc = "scaledmm_fp8", None, "-"

    def __init__(self, W):
        self.N, self.K = W.shape
        Wf = W.float()
        self.sw = (Wf.abs().amax() / FP8_MAX).clamp(min=1e-12).reshape(())
        self.Wq = (Wf / self.sw).to(torch.float8_e4m3fn).contiguous()
        self.nbytes = self.N * self.K + 4
        try:
            from vllm import _custom_ops as ops
            self._ops = ops
        except Exception:
            self._ops = None

    def _quant(self, x):
        if self._ops is not None:
            xq, sx = self._ops.scaled_fp8_quant(x)
            return xq, sx.reshape(())
        sx = (x.float().abs().amax() / FP8_MAX).clamp(min=1e-12)
        return (x.float() / sx).to(torch.float8_e4m3fn), sx.float()

    def __call__(self, x):
        xq, sx = self._quant(x)
        return torch._scaled_mm(xq, self.Wq.t(), scale_a=sx, scale_b=self.sw, out_dtype=torch.bfloat16)

    def ref(self, x):
        xq, sx = self._quant(x)
        return (xq.float() * sx) @ (self.Wq.float() * self.sw).t()


class TinygemmLin:
    """torch _weight_int4pack_mm: asymmetric uint4, bf16 scale and zero per group of 128 (4.25 bits)."""
    kind, variant, vsrc, INNER = "tinygemm_int4", None, "-", 8

    def __init__(self, W):
        self.N, self.K = W.shape
        assert self.N % 8 == 0 and self.K % (self.INNER * 16) == 0 and self.K % G == 0
        Wg = W.float().view(self.N, self.K // G, G)
        mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        scale = (mx - mn).clamp(min=1e-6) / 15.0
        q = ((Wg - mn) / scale).round().clamp(0, 15).to(torch.uint8).view(self.N, self.K)
        zero = mn + 8 * scale
        self._q, self._s, self._z = _pack4(q), scale.squeeze(-1).to(torch.bfloat16), zero.squeeze(-1).to(torch.bfloat16)
        self.sz = torch.stack([scale.squeeze(-1), zero.squeeze(-1)], -1).transpose(0, 1).contiguous().to(torch.bfloat16)
        self.pk = torch.ops.aten._convert_weight_to_int4pack((q[:, ::2] << 4 | q[:, 1::2]).contiguous(), self.INNER)
        self.nbytes = self.N * self.K // 2 + 4 * self.N * (self.K // G)

    def __call__(self, x):
        return torch.ops.aten._weight_int4pack_mm(x, self.pk, G, self.sz)

    def ref(self, x):
        qq = _unpack4(self._q).view(self.N, self.K // G, G).float()
        deq = ((qq - 8) * self._s.float()[..., None] + self._z.float()[..., None]).view(self.N, self.K)
        return x.float() @ deq.t()


class MarlinLin:
    """vLLM gptq_marlin_gemm via apply_gptq_marlin_linear, uint4b8 symmetric, bf16 scale per group of 128 (4.125 bits).
    Weights are packed in the GPTQ layout and repacked on the GPU exactly as vLLM loads a GPTQ checkpoint."""
    kind, variant, vsrc = "marlin_int4", None, "-"

    def __init__(self, W):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
        from vllm.scalar_type import scalar_types
        self.N, self.K = W.shape
        assert self.N % 64 == 0 and self.K % 128 == 0
        Wg = W.float().view(self.N, self.K // G, G)
        scale = (Wg.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
        q = ((Wg / scale).round().clamp(-8, 7) + 8).to(torch.uint8).view(self.N, self.K)
        scale = scale.squeeze(-1)
        qt = q.t().contiguous().view(self.K // 8, 8, self.N).to(torch.int32)
        packed = torch.zeros(self.K // 8, self.N, device=W.device, dtype=torch.int32)
        for j in range(8):
            packed |= qt[:, j, :] << (4 * j)
        del qt
        perm = torch.empty(0, dtype=torch.int32, device=W.device)
        self.mq = ops.gptq_marlin_repack(packed, perm, self.K, self.N, 4)
        self.ms = mu.marlin_permute_scales(scale.t().contiguous().to(torch.bfloat16), self.K, self.N, G)
        self._q, self._s = _pack4(q), scale.to(torch.bfloat16)
        self.ws = mu.marlin_make_workspace_new(W.device)
        self.g = mu.marlin_make_empty_g_idx(W.device)
        self._mu, self._st = mu, scalar_types.uint4b8
        self.nbytes = self.N * self.K // 2 + 2 * self.N * (self.K // G)

    def __call__(self, x):
        return self._mu.apply_gptq_marlin_linear(x, self.mq, self.ms, self.g, self.g, self.g, self.ws, self._st,
                                                 self.N, self.K, is_k_full=True)

    def ref(self, x):
        qq = _unpack4(self._q).view(self.N, self.K // G, G).float()
        deq = ((qq - 8) * self._s.float()[..., None]).view(self.N, self.K)
        return x.float() @ deq.t()


class CutlassFP8Lin:
    """vLLM cutlass_scaled_mm W8A8: e4m3 weights, per-row (per output channel) scales, per-token dynamic activation
    quantization on every call. Same construction as bench/ops/lib_quant.py vllm_cutlass_fp8_rw_full."""
    kind, variant, vsrc = "cutlass_fp8", None, "-"

    def __init__(self, W):
        from vllm import _custom_ops as ops
        self.N, self.K = W.shape
        assert self.N % 16 == 0 and self.K % 16 == 0
        Wf = W.float()
        self.sw = (Wf.abs().amax(1, keepdim=True) / FP8_MAX).clamp(min=1e-12).contiguous()          # [N, 1]
        self.Wq = (Wf / self.sw).to(torch.float8_e4m3fn).contiguous()
        self._ops = ops
        self.nbytes = self.N * self.K + 4 * self.N

    def _quant(self, x):
        return self._ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)

    def __call__(self, x):
        xq, sx = self._quant(x)
        return self._ops.cutlass_scaled_mm(xq, self.Wq.t(), scale_a=sx, scale_b=self.sw, out_dtype=torch.bfloat16)

    def ref(self, x):
        xq, sx = self._quant(x)
        return (xq.float() * sx) @ (self.Wq.float() * self.sw).t()


class PadLin(TorchLin):
    """cuBLAS BF16 with the single activation row padded to M=2. On some shapes cuBLAS dispatches a slower kernel at M=1
    than at M=2, so this is the fair 'best cuBLAS' baseline for batch-1 decode."""
    def __init__(self, W):
        super().__init__(W)
        self.kind = "torch_pad2"
        self._xp = torch.zeros(2, self.K, dtype=W.dtype, device=W.device)

    def __call__(self, x):
        self._xp[:1].copy_(x)
        return F.linear(self._xp, self.W)[:1]


BASELINE_CLS = {"scaledmm_fp8": ScaledMMLin, "marlin_int4": MarlinLin, "tinygemm_int4": TinygemmLin, "cutlass_fp8": CutlassFP8Lin}


def make_lin(kind, W, lib, tag):
    if kind in BASELINE_CLS:
        return BASELINE_CLS[kind](W)
    if kind == "torch":
        return TorchLin(W)
    if kind == "torch_pad2":
        return PadLin(W)
    if kind.startswith("fq_"):
        inner = OursLin(kind[3:], W, lib, tag)
        return TorchLin(inner.deq().to(torch.bfloat16))
    return OursLin(kind, W, lib, tag)


def head_kind(kind, quant_head):
    if kind in BASELINES:
        return "torch"                                       # library baselines: lm_head stays plain cuBLAS BF16
    if kind == "torch_pad2":
        return kind
    if isinstance(quant_head, str) and quant_head in KERNEL_KINDS:      # --head-kind: head kernel independent of the body
        if kind in KERNEL_KINDS:
            return quant_head
        return "fq_" + quant_head if kind.startswith("fq_") else "torch"
    if quant_head or kind in ("torch",):
        return kind
    return "bf16" if kind in KERNEL_KINDS else "torch"      # fq_* reference keeps a plain bf16 head


def rms(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rot(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Master:
    """Everything the loop needs, extracted once from the Hugging Face model (fused QKV and gate+up)."""
    def __init__(self, model, T, dev):
        cfg, m = model.config, model.model
        self.dt = next(model.parameters()).dtype
        self.H, self.nh, self.nk = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.H // self.nh
        self.I, self.V, self.eps, self.T = cfg.intermediate_size, cfg.vocab_size, cfg.rms_norm_eps, T
        dummy = torch.zeros(1, T, self.H, dtype=self.dt, device=dev)
        cos, sin = m.rotary_emb(dummy, torch.arange(T, device=dev)[None])
        self.cos, self.sin = cos[0].contiguous(), sin[0].contiguous()
        self.embed, self.norm_w, self.Whead = m.embed_tokens.weight.data, m.norm.weight.data, model.lm_head.weight.data
        self.layers = []
        for ly in m.layers:
            a, f = ly.self_attn, ly.mlp
            assert a.o_proj.bias is None and f.down_proj.bias is None
            b = None if a.q_proj.bias is None else torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).data.contiguous()
            self.layers.append(dict(
                Wqkv=torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0).data.contiguous(), bqkv=b,
                Wo=a.o_proj.weight.data.contiguous(), Wgu=torch.cat([f.gate_proj.weight, f.up_proj.weight], 0).data.contiguous(),
                Wd=f.down_proj.weight.data.contiguous(), ln1=ly.input_layernorm.weight.data, ln2=ly.post_attention_layernorm.weight.data))


class Layer:
    pass


class Decoder:
    def __init__(self, M, kind, lib, tag, quant_head, dev, graph=True):
        self.M, self.kind, self.dev = M, kind, dev
        self.layers = []
        for d in M.layers:
            L = Layer()
            L.qkv, L.o = make_lin(kind, d["Wqkv"], lib, tag), make_lin(kind, d["Wo"], lib, tag)
            L.gu, L.d = make_lin(kind, d["Wgu"], lib, tag), make_lin(kind, d["Wd"], lib, tag)
            L.bqkv, L.ln1, L.ln2 = d["bqkv"], d["ln1"], d["ln2"]
            self.layers.append(L)
        self.head = make_lin(head_kind(kind, quant_head), M.Whead, lib, tag)
        T, dt = M.T, M.dt
        self.kc = [torch.zeros(M.nk, T, M.hd, dtype=dt, device=dev) for _ in self.layers]
        self.vc = [torch.zeros(M.nk, T, M.hd, dtype=dt, device=dev) for _ in self.layers]
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.ar = torch.arange(T, device=dev)
        self.logits = torch.zeros(1, M.V, dtype=dt, device=dev)
        self.scale = M.hd ** -0.5
        self.graph = None
        self.use_graph = bool(graph and dev.type == "cuda")
        if self.use_graph:
            self.capture()

    def set_len(self, T):
        """New KV-cache length (attention cost scales with it); re-captures the graph."""
        M = self.M
        self.graph = None
        self.kc = [torch.zeros(M.nk, T, M.hd, dtype=M.dt, device=self.dev) for _ in self.layers]
        self.vc = [torch.zeros(M.nk, T, M.hd, dtype=M.dt, device=self.dev) for _ in self.layers]
        self.ar = torch.arange(T, device=self.dev)
        gc.collect()
        if self.use_graph:
            self.capture()
        else:
            self.reset()

    @torch.no_grad()
    def random_kv(self, ctx):
        """Cache filled with random values and the position set to ctx. Timing does not depend on the values; this avoids
        a token-by-token prefill of thousands of tokens for every context point. Correctness is checked separately."""
        for t in self.kc + self.vc:
            t.normal_(0.0, 0.5)
        self.pos.fill_(ctx)
        self.tok.fill_(1)
        sync(self.dev)

    def lins(self):
        return [l for L in self.layers for l in (L.qkv, L.o, L.gu, L.d)] + [self.head]

    def weight_bytes(self):
        return sum(l.nbytes for l in self.lins())

    @torch.no_grad()
    def step(self):
        M = self.M
        nh, nk, hd, I = M.nh, M.nk, M.hd, M.I
        x = F.embedding(self.tok, M.embed)
        cosT, sinT = M.cos.index_select(0, self.pos), M.sin.index_select(0, self.pos)
        notvalid = self.ar > self.pos
        for l, L in enumerate(self.layers):
            qkv = L.qkv(rms(x, L.ln1, M.eps))
            if L.bqkv is not None:
                qkv = qkv + L.bqkv
            q = qkv[:, :nh * hd].reshape(nh, hd)
            k = qkv[:, nh * hd:(nh + nk) * hd].reshape(nk, hd)
            v = qkv[:, (nh + nk) * hd:].reshape(nk, hd)
            q, k = q * cosT + rot(q) * sinT, k * cosT + rot(k) * sinT
            self.kc[l].index_copy_(1, self.pos, k.unsqueeze(1))
            self.vc[l].index_copy_(1, self.pos, v.unsqueeze(1))
            sc = torch.matmul(q.reshape(nk, nh // nk, hd), self.kc[l].transpose(1, 2))
            sc = (sc.float() * self.scale).masked_fill(notvalid, float("-inf"))
            p = torch.softmax(sc, dim=-1).to(M.dt)
            a = torch.matmul(p, self.vc[l]).reshape(1, nh * hd).contiguous()
            x = x + L.o(a)
            gu = L.gu(rms(x, L.ln2, M.eps))
            x = x + L.d(F.silu(gu[:, :I]) * gu[:, I:])
        lg = self.head(rms(x, M.norm_w, M.eps))
        self.logits.copy_(lg)
        self.tok.copy_(lg.argmax(-1))
        self.pos.add_(1)

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.step()
        self.graph = g
        self.reset()

    def run(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self.step()

    def reset(self):
        for t in self.kc + self.vc:
            t.zero_()
        self.pos.zero_()
        self.tok.zero_()
        sync(self.dev)

    @torch.no_grad()
    def prefill(self, ids, keep):
        self.reset()
        out = []
        for i, t in enumerate(ids):
            self.tok.fill_(int(t))
            self.run()
            if i < keep:
                out.append(self.logits[0].detach().to("cpu", torch.float32, copy=True))   # copy: the buffer is overwritten next step
        return torch.stack(out) if out else None


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, dev, n):
    """Mean milliseconds per call of fn over n calls."""
    sync(dev)
    if dev.type == "cuda":
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.cuda.synchronize()
        return e0.elapsed_time(e1) / n
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) * 1e3 / n


@torch.no_grad()
def gemv_only(dec, dev, steps, reps):
    """Time only the matrix products of one token (same kernels, same variants, no attention/norm/rope)."""
    M = dec.M
    xs = {}
    for K in {l.K for l in dec.lins()}:
        xs[K] = (torch.rand(1, K, device=dev) - 0.5).to(M.dt).contiguous()

    def f():
        for L in dec.layers:
            L.qkv(xs[L.qkv.K]); L.o(xs[L.o.K]); L.gu(xs[L.gu.K]); L.d(xs[L.d.K])
        dec.head(xs[dec.head.K])
    f()
    sync(dev)
    if dev.type == "cuda":
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            f()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        fn = g.replay
    else:
        fn = f
    return statistics.median([timed(fn, dev, steps) for _ in range(reps)])


@torch.no_grad()
def tune_group(lins, x, dev, iters=3, reps=3):
    """Pick the fastest correct variant for a group of same-shape layers. Rotating over all layers' weights defeats the L2."""
    ref = lins[0](x).float().clone()
    best = None
    for v in range(len(lins[0].variants)):
        for ln in lins:
            ln.variant = v
        try:
            y = lins[0](x).float()
            sync(dev)
        except RuntimeError:
            continue
        if ((y - ref).abs().max() / ref.abs().max()).item() > GATE:
            continue
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for ln in lins:
                ln(x)
        t = min(timed(g.replay, dev, iters) for _ in range(reps))
        del g
        if best is None or t < best[0]:
            best = (t, v)
    for ln in lins:
        ln.variant, ln.vsrc = best[1], "tuned-now"
    return best


def tune_all(dec, dev):
    M = dec.M
    out = {}
    for name in ("qkv", "o", "gu", "d"):
        lins = [getattr(L, name) for L in dec.layers]
        if lins[0].kind not in KERNEL_KINDS:
            return out
        x = (torch.rand(1, lins[0].K, device=dev) - 0.5).to(M.dt).contiguous()
        t, v = tune_group(lins, x, dev)
        out[name] = {"variant_id": v, "ms_for_all_layers": round(t, 4)}
    if dec.head.kind in KERNEL_KINDS:
        x = (torch.rand(1, dec.head.K, device=dev) - 0.5).to(M.dt).contiguous()
        t, v = tune_group([dec.head], x, dev)
        out["head"] = {"variant_id": v, "ms": round(t, 4)}
    return out


@torch.no_grad()
def op_checks(dec, dev):
    """Gate 2e-2 on every kernel of layer 0 and the head, against fp32 math on the stored (dequantized) weights."""
    rows = []
    for name, ln in (("qkv", dec.layers[0].qkv), ("o", dec.layers[0].o), ("gu", dec.layers[0].gu), ("d", dec.layers[0].d), ("head", dec.head)):
        if ln.kind not in KERNEL_KINDS and ln.kind not in BASELINES:
            continue
        x = (torch.rand(1, ln.K, device=dev) - 0.5).to(dec.M.dt).contiguous()
        y = ln(x).float().clone()
        ref = ln.ref(x) if hasattr(ln, "ref") else x.float() @ ln.deq().t()
        err = ((y - ref).abs().max() / ref.abs().max()).item()
        rows.append({"op": name, "N": ln.N, "K": ln.K, "rel_err": err, "ok": err < GATE})
    return rows


def compare(a, b):
    agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    rel = ((a - b).abs().amax(-1) / b.abs().amax(-1)).max().item()
    return {"top1_agree": agree, "max_rel_logit_err": rel}


class PowerMeter:
    """GPU board power from NVML (pynvml) or, failing that, nvidia-smi. Reports what the driver reports for the GPU only;
    on GB10 that excludes the CPU and the LPDDR memory, so energy per token is a lower bound for the whole module."""
    def __init__(self, dev):
        self.ok, self.mode, self.s = False, None, []
        if dev.type != "cuda":
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            self.nv.nvmlDeviceGetPowerUsage(self.h)
            self.ok, self.mode = True, "pynvml"
            return
        except Exception:
            pass
        try:
            float(self._smi())
            self.ok, self.mode = True, "nvidia-smi"
        except Exception:
            pass

    @staticmethod
    def _smi():
        o = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        return float(o)

    def _read(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0 if self.mode == "pynvml" else self._smi()

    def _loop(self):
        gap = 0.02 if self.mode == "pynvml" else 0.2
        while not self._stop:
            try:
                self.s.append(self._read())
            except Exception:
                pass
            time.sleep(gap)

    def start(self):
        self.s, self._stop = [], False
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def stop(self):
        self._stop = True
        self.t.join()
        return statistics.mean(self.s) if self.s else None

    def idle(self, secs=2.0):
        if not self.ok:
            return None
        self.start()
        time.sleep(secs)
        return self.stop()


def run_backend(M, kind, args, ids, lib, dev, refs, P):
    """Build, check, time one backend. refs: logits of reference backends (HF, torch, fq_*) on the first nchk tokens."""
    res = {"backend": kind, "quant_lm_head": bool(args.quant_lm_head),
           "head_kind": args.quant_lm_head if isinstance(args.quant_lm_head, str) else ("same_as_body" if args.quant_lm_head else "bf16")}
    try:
        dec = Decoder(M, kind, lib, args.tag, args.quant_lm_head, dev, graph=not args.no_graph)
    except Exception as e:
        if kind not in BASELINES:
            raise
        res.update({"checks_ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        P(f"[{kind}] could not be built: {res['error']}")
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return res
    if args.tune and kind in KERNEL_KINDS and dev.type == "cuda":
        res["tuned_now"] = tune_all(dec, dev)
        dec.capture()                                   # graph holds the old variants: re-capture with the tuned ones
    res["variants"] = {n: {"id": getattr(dec.layers[0], n).variant, "src": getattr(dec.layers[0], n).vsrc}
                       for n in ("qkv", "o", "gu", "d")}
    res["variants"]["head"] = {"id": dec.head.variant, "src": dec.head.vsrc}
    ok = True
    if args.check:
        res["op_checks"] = op_checks(dec, dev)
        ok &= all(r["ok"] for r in res["op_checks"])
        lg = dec.prefill(ids[:args.nchk], args.nchk)
        refs[kind] = lg
        ref_name = "hf" if kind == "torch" else (kind if kind.startswith("fq_") else "fq_" + kind if kind in ("fp8", "int4") else "torch")
        if ref_name in refs and ref_name != kind:
            c = compare(lg, refs[ref_name])
            c["vs"] = ref_name
            c["ok"] = c["top1_agree"] >= args.agree_min and c["max_rel_logit_err"] <= args.rel_max
            if kind in BASELINES:                      # W8A8 / other quantization changes the model: report, do not gate
                c["ok"], c["informational"] = True, True
            res["e2e_check"] = c
            ok &= c["ok"]
    res["checks_ok"] = bool(ok)
    P(f"[{kind}] checks {'OK' if ok else 'FAIL'}  " + json.dumps({k: res[k] for k in ("op_checks", "e2e_check") if k in res}, default=float))
    if (ok or args.time_anyway) and not kind.startswith("fq_"):
        wb = dec.weight_bytes()
        res["weight_bytes"], res["by_ctx"] = wb, {}
        pm = PowerMeter(dev) if args.power else None
        idle_w = pm.idle() if pm is not None and pm.ok else None
        res["power_mode"], res["idle_power_w"] = (pm.mode if pm is not None and pm.ok else None), idle_w
        g = None
        for ci, ctx in enumerate(args.ctx_list):
            dec.set_len(((ctx + args.steps + 8 + 63) // 64) * 64)
            dec.random_kv(ctx)
            ms = []
            if pm is not None and pm.ok:
                pm.start()
            for _ in range(args.reps):
                dec.pos.fill_(ctx); dec.tok.fill_(1)
                ms.append(timed(dec.run, dev, args.steps))
            watts = pm.stop() if pm is not None and pm.ok else None
            med = statistics.median(ms)
            r = {"ms_per_token_all_reps": [round(m, 4) for m in ms], "ms_per_token": round(med, 4), "tokens_per_s": round(1e3 / med, 2),
                 "effective_gbps": round(wb / med / 1e6, 1), "ctx": ctx, "cache_len": dec.ar.numel()}
            if args.b0_gbps:
                r["pct_of_B0"] = round(100 * wb / med / 1e6 / args.b0_gbps, 1)
            if watts is not None:
                r["mean_power_w"] = round(watts, 2)
                r["joules_per_token"] = round(watts * med / 1e3, 4)
                if idle_w is not None:
                    r["joules_per_token_net_of_idle"] = round(max(watts - idle_w, 0.0) * med / 1e3, 4)
            if g is None:
                g = gemv_only(dec, dev, args.steps, args.reps)
                res.update({"gemv_only_ms": round(g, 4), "gemv_only_gbps": round(wb / g / 1e6, 1)})
            r["other_ms"] = round(med - g, 4)
            res["by_ctx"][str(ctx)] = r
            if ci == 0:
                res.update({k: r[k] for k in ("ms_per_token", "tokens_per_s", "effective_gbps", "ctx", "cache_len", "other_ms")
                            + (("pct_of_B0",) if "pct_of_B0" in r else ()) + (("mean_power_w", "joules_per_token") if watts is not None else ())})
            P(f"[{kind}] ctx {ctx}: {med:.3f} ms/token = {1e3 / med:.1f} tok/s | weights {wb / 1e9:.2f} GB -> {wb / med / 1e6:.0f} GB/s"
              + (f" ({r['pct_of_B0']}% of B0)" if args.b0_gbps else "") + f" | gemv-only {g:.3f} ms, other {med - g:.3f} ms"
              + (f" | {r['mean_power_w']} W, {r['joules_per_token']} J/token" if watts is not None else ""))
    del dec
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


class MockLib:
    """Pure-torch stand-in for GemvLib so the integration (pointers, layouts, argument order) can be tested on CPU."""
    def __init__(self):
        mk = lambda: [{"id": i, "R": r, "U": 1, "W": 4, "S": 0, "H": 1} for i, r in enumerate((1, 2, 4))]
        self.variants, self.variants_fp8, self.variants_int4 = mk(), mk(), mk()

    @staticmethod
    def _v(ptr, shape, dt):
        n = 1
        for s in shape:
            n *= s
        buf = (ctypes.c_char * (n * torch.empty((), dtype=dt).element_size())).from_address(ptr)
        return torch.frombuffer(buf, dtype=dt).view(*shape)

    def bf16(self, W, x, y, N, K, v, stream=None):
        bf = torch.bfloat16
        self._v(y, (N,), bf).copy_((self._v(W, (N, K), bf).float() @ self._v(x, (K,), bf).float()).to(bf))

    def fp8(self, q, s, x, y, N, K, v, stream=None):
        bf = torch.bfloat16
        d = dequant_fp8(self._v(q, (N, K), torch.uint8), self._v(s, (N,), torch.float32))
        self._v(y, (N,), bf).copy_((d @ self._v(x, (K,), bf).float()).to(bf))

    def int4(self, q, s, x, y, N, K, v, stream=None):
        bf = torch.bfloat16
        d = dequant_int4(self._v(q, (N, K // 2), torch.uint8), self._v(s, (N, K // 128), torch.float16))
        self._v(y, (N,), bf).copy_((d @ self._v(x, (K,), bf).float()).to(bf))


class _FakeBase(TorchLin):
    """CPU stand-in for a library baseline: fp8 fake-quant weights in a TorchLin, with the .ref() the real ones have."""
    def __init__(self, W, kind):
        q, sc = quantize_fp8_rowwise(W.float())
        super().__init__(dequant_fp8(q, sc).to(torch.bfloat16))
        self.kind = kind

    def ref(self, x):
        return x.float() @ self.W.float().t()


def get_ids(tok, n):
    text = ""
    try:
        from datasets import load_dataset
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    except Exception:
        pass
    if len(text) < 20000:
        text = ("The quick brown fox jumps over the lazy dog. Memory-bound kernels read each weight exactly once per token, "
                "so decode speed is set by how many bytes the weights occupy. ") * 400
    ids = tok(text, return_tensors="pt").input_ids[0]
    assert len(ids) >= n, (len(ids), n)
    return ids[:n].tolist()


def selftest():
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
    dev = torch.device("cpu")
    lib = MockLib()
    torch.manual_seed(0)
    cases = [("llama", LlamaForCausalLM(LlamaConfig(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                                                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                                    rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                                  "high_freq_factor": 4.0, "original_max_position_embeddings": 64}))),
             ("qwen2", Qwen2ForCausalLM(Qwen2Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                                                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)))]
    for name, model in cases:
        model.eval()
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(8.0) if p.dim() == 2 else None     # larger weights -> non-flat logits, so top-1 agreement means something
        ids = torch.randint(0, 512, (40,)).tolist()
        T = 64
        # 1. decode loop vs HF in fp32 (exactness of RoPE / GQA / mask / norm / bias / residual logic)
        m32 = model.float()
        M32 = Master(m32, T, dev)
        d32 = Decoder(M32, "torch", lib, "", False, dev, graph=False)
        mine = d32.prefill(ids, 24)
        with torch.no_grad():
            hf = m32(torch.tensor([ids[:24]])).logits[0].float()
        c = compare(mine, hf)
        print(f"[{name}] fp32 decode vs HF: {c}")
        assert c["max_rel_logit_err"] < 1e-3 and c["top1_agree"] == 1.0, c
        # 2. bf16 path with mock kernels: layouts, pointers, argument order
        mb = model.to(torch.bfloat16)
        M = Master(mb, T, dev)
        refs = {}
        args = argparse.Namespace(quant_lm_head=False, tag="", tune=False, no_graph=True, check=True, nchk=24, agree_min=0.5,
                                  rel_max=0.2, time_anyway=False, ctx=32, ctx_list=[16, 32], power=False, steps=2, reps=1, b0_gbps=0)
        with torch.no_grad():
            refs["hf"] = mb(torch.tensor([ids[:24]])).logits[0].float()
        P = lambda s: print(s[:260])
        for kind in ("torch", "fq_fp8", "fq_int4", "bf16", "fp8", "int4"):
            r = run_backend(M, kind, args, ids, lib, dev, refs, P)
            assert r["checks_ok"], (name, kind, r)
        # the same quantized weights through kernel vs cuBLAS must agree closely (this is what catches a layout bug)
        for kind in ("fp8", "int4"):
            c = compare(refs[kind], refs["fq_" + kind])
            print(f"[{name}] {kind} kernel(mock) vs fq: {c}")
            assert c["max_rel_logit_err"] < 0.25, c   # bf16 rounding noise of this random model is ~0.05 (torch vs HF)
        # 2b. v2 plumbing: library-baseline classes are replaced by fake-quant stand-ins (the real ones need a GPU + vLLM)
        saved = dict(BASELINE_CLS)
        for k in BASELINES:
            BASELINE_CLS[k] = (lambda W, k=k: _FakeBase(W, k))
        for kind in BASELINES:
            r = run_backend(M, kind, args, ids, lib, dev, refs, P)
            assert r["checks_ok"] and set(r["by_ctx"]) == {"16", "32"} and "e2e_check" in r and r["e2e_check"]["informational"], (name, kind, r)
            assert r["head_is_torch"] if "head_is_torch" in r else True
        d = Decoder(M, "scaledmm_fp8", lib, "", False, dev, graph=False)
        assert d.head.kind == "torch" and d.layers[0].qkv.kind == "scaledmm_fp8"
        BASELINE_CLS.update(saved)
        print(f"[{name}] baselines plumbing ok: context sweep {sorted(r['by_ctx'])}, informational e2e {r['e2e_check']}")
        # 2c. v3: padded-cuBLAS baseline must equal plain cuBLAS and run through the whole loop; hybrid head (INT4 body + FP8 head)
        Wt = torch.randn(64, 128, dtype=torch.bfloat16) * 0.05
        xt = torch.randn(1, 128).to(torch.bfloat16)
        yp, yt = PadLin(Wt)(xt).float(), TorchLin(Wt)(xt).float()
        assert yp.shape == yt.shape and ((yp - yt).abs().max() / yt.abs().max()).item() < 1e-2
        r = run_backend(M, "torch_pad2", args, ids, lib, dev, refs, P)
        assert r["checks_ok"] and set(r["by_ctx"]) == {"16", "32"} and r["e2e_check"]["vs"] == "torch", (name, r)
        dpad = Decoder(M, "torch_pad2", lib, "", False, dev, graph=False)
        assert dpad.head.kind == "torch_pad2" and dpad.layers[0].qkv.kind == "torch_pad2"
        argsH = argparse.Namespace(**{**vars(args), "quant_lm_head": "fp8"})
        refsH = {"hf": refs["hf"]}
        for kind in ("fq_int4", "int4"):
            r = run_backend(M, kind, argsH, ids, lib, dev, refsH, P)
            assert r["checks_ok"] and r["head_kind"] == "fp8", (name, kind, r)
        assert r["e2e_check"]["vs"] == "fq_int4"
        dh = Decoder(M, "int4", lib, "", "fp8", dev, graph=False)
        assert dh.head.kind == "fp8" and dh.layers[0].qkv.kind == "int4"
        dq = Decoder(M, "fq_int4", lib, "", "fp8", dev, graph=False)
        assert torch.equal(dq.head.W, OursLin("fp8", M.Whead, lib, "").deq().to(torch.bfloat16)), "fq reference head must be the FP8-dequantized head"
        assert Decoder(M, "int4", lib, "", False, dev, graph=False).head.kind == "bf16"
        assert Decoder(M, "int4", lib, "", True, dev, graph=False).head.kind == "int4"
        print(f"[{name}] v3 plumbing ok: torch_pad2 loop, hybrid INT4 body + FP8 head (e2e vs fq reference {r['e2e_check']['top1_agree']:.2f})")
        # 3. a deliberately wrong layout must be caught: swap scale pointer and activation pointer
        bad = MockLib()
        orig = bad.fp8
        bad.fp8 = lambda q, s, x, y, N, K, v, stream=None: orig(q, x, s, y, N, K, v)
        r = run_backend(M, "fp8", args, ids, bad, dev, {"hf": refs["hf"], "fq_fp8": refs["fq_fp8"]}, P)
        assert not r["checks_ok"], "SELFTEST FAIL: swapped-pointer bug not caught"
        print(f"[{name}] swapped-pointer bug is caught (op gate: {[round(o['rel_err'], 3) for o in r['op_checks']]})")
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="", help="platform tag of src/tuned/<tag>.json (gb10, rtxpro5000, rtx6000ada)")
    ap.add_argument("--backends", default="torch,bf16,fp8,int4")
    ap.add_argument("--ctx", type=int, default=512, help="tokens already in the KV cache when timing starts")
    ap.add_argument("--ctx-list", default="", help="comma list of context lengths to time (default: just --ctx), e.g. 128,512,2048,4096")
    ap.add_argument("--power", action="store_true", help="sample GPU power during timing and report joules per token")
    ap.add_argument("--steps", type=int, default=64, help="decode steps per timed repetition")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--nchk", type=int, default=24)
    ap.add_argument("--agree-min", type=float, default=0.85); ap.add_argument("--rel-max", type=float, default=0.2)
    ap.add_argument("--quant-lm-head", action="store_true")
    ap.add_argument("--head-kind", default="", choices=["", "bf16", "fp8", "int4"], help="lm_head kernel kind independent of the body (overrides --quant-lm-head)")
    ap.add_argument("--tune", action="store_true", help="re-pick the variant per layer shape on the real layer weights")
    ap.add_argument("--no-graph", action="store_true"); ap.add_argument("--no-check", dest="check", action="store_false")
    ap.add_argument("--time-anyway", action="store_true")
    ap.add_argument("--b0-gbps", type=float, default=0.0, help="measured read ceiling of this GPU, for % of B0")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    assert args.model and args.out
    if args.head_kind:
        args.quant_lm_head = args.head_kind
    args.ctx_list = [int(c) for c in args.ctx_list.split(",")] if args.ctx_list else [args.ctx]
    args.ctx = args.ctx_list[0]
    cmax = max(args.ctx_list)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from paia_gemv.loader import GemvLib
    dev = torch.device(args.device)
    P = lambda s: print(s, flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    ids = get_ids(tok, max(cmax, args.nchk) + 2)
    T = ((cmax + args.steps + 8 + 63) // 64) * 64
    refs = {}
    with torch.no_grad():
        refs["hf"] = model(torch.tensor([ids[:args.nchk]], device=dev)).logits[0].float().cpu()
    M = Master(model, T, dev)
    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    lib = GemvLib()
    kinds = []
    for b in args.backends.split(","):
        if args.check and b in ("fp8", "int4"):
            kinds.append("fq_" + b)               # reference for the end-to-end check, built first
        kinds.append(b)
    out = {"model": args.model, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__,
           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "args": {k: v for k, v in vars(args).items()}, "lib": lib.path, "results": {}}
    P(f"E5 {args.model} on {out['device']}  ctx {args.ctx}  cache {T}  steps {args.steps} x {args.reps}  quant_lm_head={args.quant_lm_head}")
    for kind in kinds:
        try:
            out["results"][kind] = run_backend(M, kind, args, ids, lib, dev, refs, P)
        except Exception as e:                     # one bad backend must not lose the others
            import traceback; traceback.print_exc()
            out["results"][kind] = {"backend": kind, "checks_ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        json.dump(out, open(args.out, "w"), indent=1, default=float)
    base = out["results"].get("torch", {}).get("ms_per_token")
    P("\nsummary (ms/token, tokens/s, speedup over the cuBLAS loop, J/token):")
    for k, r in out["results"].items():
        for c, rc in r.get("by_ctx", {}).items():
            P(f"  {k:14s} ctx {c:>5s} {rc['ms_per_token']:8.3f} ms  {rc['tokens_per_s']:7.1f} tok/s  "
              + (f"x{out['results']['torch']['by_ctx'][c]['ms_per_token'] / rc['ms_per_token']:.3f}  " if "torch" in out["results"] and c in out["results"]["torch"].get("by_ctx", {}) else "")
              + (f"{rc['joules_per_token']} J/token" if "joules_per_token" in rc else ""))
        if "error" in r:
            P(f"  {k:14s} ERROR {r['error']}")
    P("DONE " + args.out)


if __name__ == "__main__":
    main()
