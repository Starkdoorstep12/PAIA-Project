#!/usr/bin/env python3
"""Does quantizing ONLY the lm_head (the one layer E5 keeps in BF16) cost quality?
The final hidden state of every window is computed once; the logits are then formed with the original head and with the
RTN FP8 (row-wise) and RTN INT4 (symmetric g128) heads, in exactly the format our kernels read (src/paia_gemv/quant.py).
Reports perplexity, delta, top-1 agreement with the BF16 head and KL(BF16 head || quantized head) on WikiText-2 test.
Usage: python head_quant_ppl.py --model meta-llama/Llama-3.1-8B --out headq_llama.json --windows 40 --seq 2048
       python head_quant_ppl.py --selftest"""
import argparse, gc, json, math, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
import e5_decode as E
from paia_gemv.quant import quantize_fp8_rowwise, dequant_fp8, quantize_int4_g128, dequant_int4


def head_variants(W):
    out = {"bf16": W}
    q, s = quantize_fp8_rowwise(W.float())
    out["fp8"] = dequant_fp8(q, s).to(W.dtype)
    p, s = quantize_int4_g128(W.float())
    out["int4"] = dequant_int4(p, s).to(W.dtype)
    return out


@torch.no_grad()
def eval_heads(model, ids, seq, windows, heads, dev):
    names = list(heads)                       # names[0] is the reference head
    nll = {n: 0.0 for n in names}
    kl = {n: 0.0 for n in names}
    agree = {n: 0 for n in names}
    tot, hf_gap = 0, None
    for w in range(windows):
        x = torch.tensor([ids[w * seq:(w + 1) * seq]], device=dev)
        h = model.model(input_ids=x).last_hidden_state[0]            # [seq, H], after the final norm
        tgt = x[0, 1:]
        lp = {}
        for n in names:
            lg = F.linear(h, heads[n])[:-1].float()
            lp[n] = torch.log_softmax(lg, -1)
            nll[n] += -lp[n].gather(1, tgt[:, None]).sum().item()
        if w == 0:                                                   # our split forward must equal the full HF forward
            full = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
            hf_gap = (-full.gather(1, tgt[:, None]).mean().item()) - (-lp[names[0]].gather(1, tgt[:, None]).mean().item())
            del full
        pb = lp[names[0]].exp()
        for n in names:
            kl[n] += (pb * (lp[names[0]] - lp[n])).sum().item()
            agree[n] += (lp[n].argmax(-1) == lp[names[0]].argmax(-1)).sum().item()
        tot += tgt.numel()
        del lp, pb
    res = {n: {"nll_per_token": nll[n] / tot, "ppl": math.exp(nll[n] / tot), "kl_vs_bf16_head": kl[n] / tot,
               "top1_agree_vs_bf16_head": agree[n] / tot} for n in names}
    for n in names:
        res[n]["ppl_delta_vs_bf16_head"] = res[n]["ppl"] - res[names[0]]["ppl"]
    return res, tot, hf_gap


def selftest():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    dev = torch.device("cpu")
    V = 512
    m = LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=False)).eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(6.0)
    m = m.to(torch.bfloat16)
    ids = torch.randint(0, V, (4 * 32,)).tolist()
    heads = head_variants(m.lm_head.weight.data)
    heads["same"] = m.lm_head.weight.data.clone()
    heads["zero"] = torch.zeros_like(m.lm_head.weight.data)
    res, tot, gap = eval_heads(m, ids, 32, 4, heads, dev)
    print({k: {a: round(b, 4) for a, b in v.items()} for k, v in res.items()}, tot, gap)
    assert tot == 4 * 31
    assert abs(gap) < 2e-3, gap                                             # split forward == HF forward
    assert res["same"]["top1_agree_vs_bf16_head"] == 1.0 and abs(res["same"]["kl_vs_bf16_head"]) < 1e-7
    assert abs(res["zero"]["ppl"] - V) / V < 1e-3                           # a dead head must give uniform predictions: ppl = vocab
    for n in ("fp8", "int4"):
        assert 0.0 <= res[n]["top1_agree_vs_bf16_head"] <= 1.0 and res[n]["kl_vs_bf16_head"] >= -1e-6 and math.isfinite(res[n]["ppl"])
    assert res["fp8"]["kl_vs_bf16_head"] < res["int4"]["kl_vs_bf16_head"] < res["zero"]["kl_vs_bf16_head"]
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    assert args.model and args.out
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    ids = E.get_ids(tok, args.windows * args.seq + 1)                       # asserts there is enough real text (the fallback text is too short)
    heads = head_variants(model.lm_head.weight.data)
    t0 = time.time()
    res, tot, gap = eval_heads(model, ids, args.seq, args.windows, heads, dev)
    out = {"model": args.model, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tokens": tot, "windows": args.windows, "seq": args.seq, "tied_embeddings": bool(model.config.tie_word_embeddings),
           "split_vs_full_hf_nll_gap": gap, "seconds": round(time.time() - t0, 1), "heads": res}
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"{args.model}: {tot} tokens, split-vs-HF nll gap {gap:.2e}")
    for n, r in res.items():
        print(f"  head {n:5s} ppl {r['ppl']:.4f} (delta {r['ppl_delta_vs_bf16_head']:+.4f})  top1 agree {r['top1_agree_vs_bf16_head']:.4f}  KL {r['kl_vs_bf16_head']:.5f}")
    print("DONE " + args.out)


if __name__ == "__main__":
    main()
