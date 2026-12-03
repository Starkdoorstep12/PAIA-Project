#!/usr/bin/env python3
"""vLLM offline engine at batch 1: decode milliseconds per token of the serving stack our E5 loop is compared with.
One prompt of --ctx real tokens, then --gen greedy tokens with ignore_eos. Decode time = (time for gen tokens - time for 1 token) / (gen - 1),
so prefill and engine start-up cancel. CUDA graphs on (enforce_eager=False), BF16 or dynamic FP8 (--quant fp8).
Usage: python vllm_decode.py --model meta-llama/Llama-3.1-8B --quant none|fp8 --out vllm_x.json --util 0.25
       python vllm_decode.py --selftest   (fake engine, no GPU)"""
import argparse, gc, json, statistics, sys, time


def measure(llm, SamplingParams, ids, gen, reps, now=time.perf_counter):
    prompt = {"prompt_token_ids": ids}
    s1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sn = SamplingParams(temperature=0.0, max_tokens=gen, min_tokens=gen, ignore_eos=True)
    for _ in range(2):                                           # warm-up: graph capture, kernel loading
        llm.generate([prompt], sn, use_tqdm=False)
    out, per = [], []
    for _ in range(reps):
        t = now(); llm.generate([prompt], s1, use_tqdm=False); t1 = now() - t
        t = now(); o = llm.generate([prompt], sn, use_tqdm=False); tn = now() - t
        n = len(o[0].outputs[0].token_ids)
        assert n == gen, f"engine returned {n} tokens, expected {gen}"
        per.append((tn - t1) / (gen - 1) * 1e3)
        out.append({"prefill_plus_1_s": round(t1, 4), "gen_s": round(tn, 4)})
    med = statistics.median(per)
    return {"ms_per_token": round(med, 4), "tokens_per_s": round(1e3 / med, 2), "ms_per_token_all_reps": [round(x, 4) for x in per], "runs": out}


def selftest():
    class Tok:
        def __init__(self, n): self.token_ids = [0] * n
    class Out:
        def __init__(self, n): self.outputs = [Tok(n)]
    class SP:
        def __init__(self, **kw): self.__dict__.update(kw)
    class FakeLLM:
        def generate(self, prompts, sp, use_tqdm=False):
            time.sleep(0.02 + 0.003 * (sp.max_tokens - 1))      # 20 ms "prefill" + 3 ms per decoded token
            return [Out(sp.max_tokens)]
    r = measure(FakeLLM(), SP, [1, 2, 3], 16, 3)
    assert 2.5 < r["ms_per_token"] < 4.5 and 200 < r["tokens_per_s"] < 400, r
    print("SELFTEST OK", r["ms_per_token"], "ms/token")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--quant", default="none", choices=["none", "fp8"])
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--gen", type=int, default=128); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--util", type=float, default=0.25); ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--no-inductor", action="store_true")
    ap.add_argument("--max-batched", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    assert a.model and a.out
    import e5_decode as E
    from transformers import AutoTokenizer
    ids = E.get_ids(AutoTokenizer.from_pretrained(a.model), a.ctx + 2)[:a.ctx]
    import torch, vllm
    from vllm import LLM, SamplingParams
    try:
        from transformers import PreTrainedTokenizerBase as _T
        if not hasattr(_T, "all_special_tokens_extended"):
            _T.all_special_tokens_extended = property(lambda self: list(self.all_special_tokens))
    except Exception as e:
        print("tokenizer shim skipped:", e)
    extra = {"compilation_config": {"use_inductor": False}} if a.no_inductor else {}
    if a.max_batched > 0:
        extra["max_num_batched_tokens"] = a.max_batched
    llm = LLM(model=a.model, dtype="bfloat16", quantization=None if a.quant == "none" else a.quant, max_model_len=a.max_len,
              gpu_memory_utilization=a.util, enforce_eager=False, seed=0, skip_tokenizer_init=True, **extra)
    res = {"model": a.model, "quant": a.quant, "engine": f"vllm {vllm.__version__}", "ctx": a.ctx, "gen": a.gen, "util": a.util, "no_inductor": a.no_inductor, "max_batched": a.max_batched,
           "device": torch.cuda.get_device_name(0), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
    res.update(measure(llm, SamplingParams, ids, a.gen, a.reps))
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"vLLM {a.quant} {a.model}: {res['ms_per_token']} ms/token = {res['tokens_per_s']} tok/s (ctx {a.ctx}, batch 1)")
    print("DONE " + a.out)


if __name__ == "__main__":
    main()
