"""Evaluate a checkpoint: new-task accuracy (GSM8K test), forgetting benchmarks, and KL to the base model.

  python llm/evaluate.py --model runs/sft_gold/lr1e-5/checkpoint-60 --base Qwen/Qwen2.5-0.5B-Instruct \
      --out runs/sft_gold/lr1e-5/checkpoint-60/metrics.json

Writes metrics.json:
  gsm8k, gsm8k_strict (boxed only), format_rate, mean_len (tokens), trunc_rate
  kl_fwd, kl_rev (+ _se), l2_to_base, [kl_fwd_general, kl_rev_general]
  bench {task: score}, prior_avg
  protocol {...}   every setting that defines the eval protocol (aggregate.py refuses to mix protocols)
plus per-item files next to it for bootstrap CIs: metrics_gsm8k_outputs.jsonl, metrics_bench_items.json.

KL uses responses sampled from the BASE model (cached once), then sums the exact per-token
KL(pi0(.|ctx) || pi(.|ctx)) over the response, computed in fp32 (PLAN §2.2, §13.8).

On CUDA each stage (gsm8k / kl-sampling / kl / bench) runs in its own subprocess so vLLM and HF models never share
a process (PLAN §13.13): this is what makes 16 GB cards work. Stages are resumable: finished stages leave a
partial json that is reused if the evaluation is restarted.
"""
import argparse, hashlib, json, os, subprocess, sys
import torch
import torch.nn.functional as F
from common import read_jsonl, write_jsonl, is_correct, extract_answer, last_boxed

DEFAULT_TASKS = "hellaswag,winogrande,arc_challenge,truthfulqa_mc2,mmlu,ifeval"
CHAT_TASKS = "ifeval,humaneval,humaneval_instruct"  # generation tasks get the chat template; loglikelihood tasks don't
METRIC = {"hellaswag": "acc_norm", "winogrande": "acc", "arc_challenge": "acc_norm", "truthfulqa_mc2": "acc",
          "mmlu": "acc", "ifeval": "prompt_level_strict_acc", "humaneval": "pass@1", "humaneval_instruct": "pass@1"}
STAGES = ["gsm8k", "klsamp", "kl", "bench"]


def side_file(a, suffix):
    return os.path.splitext(a.out)[0] + suffix


def protocol(a):
    return dict(test_prompts=os.path.basename(a.test_prompts), n_gsm8k=a.n_gsm8k, max_tokens=a.max_tokens,
                n_kl=a.n_kl, kl_general=os.path.basename(a.kl_general_prompts) if a.kl_general_prompts else "",
                n_kl_general=a.n_kl_general if a.kl_general_prompts else 0, tasks=a.tasks, chat_tasks=a.chat_tasks,
                bench_limit=a.bench_limit, mmlu_limit=a.mmlu_limit, base=a.base)


# ---------------------------------------------------------------- GSM8K
def eval_gsm8k(a):
    from gen import Generator
    rows = read_jsonl(a.test_prompts)[: a.n_gsm8k or None]
    g = Generator(a.model, backend=a.backend, max_model_len=2048, gpu_mem=a.gpu_mem)
    outs = g.generate([r["prompt"] for r in rows], n=1, temperature=0.0, max_tokens=a.max_tokens, return_meta=True)
    recs = []
    for r, o in zip(rows, outs):
        o = o[0]
        recs.append(dict(gold=r["gold"], pred=extract_answer(o["text"]), correct=is_correct(o["text"], r["gold"]),
                         correct_strict=extract_answer(o["text"], strict=True) == r["gold"],
                         boxed=last_boxed(o["text"]) is not None, n_tokens=o["n_tokens"], truncated=o["truncated"],
                         text=o["text"]))
    write_jsonl(recs, side_file(a, "_gsm8k_outputs.jsonl"))
    n = len(recs)
    return dict(gsm8k=sum(r["correct"] for r in recs) / n, gsm8k_strict=sum(r["correct_strict"] for r in recs) / n,
                format_rate=sum(r["boxed"] for r in recs) / n, mean_len=sum(r["n_tokens"] for r in recs) / n,
                trunc_rate=sum(r["truncated"] for r in recs) / n, n_gsm8k=n)


# ---------------------------------------------------------------- KL to base
def _cache_path(a, prompts_file, n):
    h = hashlib.md5(f"{a.base}|{os.path.abspath(prompts_file)}|{n}|{a.max_tokens}".encode()).hexdigest()[:8]
    return os.path.join(a.cache, f"base_samples_{os.path.basename(prompts_file).split('.')[0]}_{h}.jsonl")


def kl_sets(a):
    s = [("", a.test_prompts, a.n_kl)]
    if a.kl_general_prompts:
        s.append(("_general", a.kl_general_prompts, a.n_kl_general))
    return s


def base_samples(a, prompts_file, n):
    """Sample responses from the base model once (temperature 1) and cache them; shared by every checkpoint."""
    path = _cache_path(a, prompts_file, n)
    if os.path.exists(path):
        return read_jsonl(path)
    from gen import Generator
    rows = read_jsonl(prompts_file)[:n]
    g = Generator(a.base, backend=a.backend, gpu_mem=a.gpu_mem)
    outs = g.generate([r["prompt"] for r in rows], n=1, temperature=1.0, max_tokens=a.max_tokens, seed=123)
    data = [{"prompt": r["prompt"], "response": o[0]} for r, o in zip(rows, outs)]
    os.makedirs(a.cache, exist_ok=True)
    write_jsonl(data, path)
    return data


def stage_klsamp(a):
    for _, f, n in kl_sets(a):
        base_samples(a, f, n)
    return {}


@torch.no_grad()
def stage_kl(a):
    from transformers import AutoTokenizer
    from trlcompat import load_causal_lm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.base)  # always the base tokenizer (§13.8)
    m0 = load_causal_lm(a.base, torch.float32).to(dev).eval()
    m1 = load_causal_lm(a.model, torch.float32).to(dev).eval()
    out = {}
    for suffix, f, n in kl_sets(a):
        fwd, rev = [], []
        for s in base_samples(a, f, n):
            p = tok.apply_chat_template(s["prompt"], tokenize=False, add_generation_prompt=True)
            pid = tok(p, add_special_tokens=False)["input_ids"]
            rid = tok(s["response"] + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
            ids = torch.tensor([pid + rid], device=dev)
            sl = slice(len(pid) - 1, ids.shape[1] - 1)  # positions predicting the response tokens (incl. EOS)
            l0 = F.log_softmax(m0(ids).logits[0, sl].float(), -1)
            l1 = F.log_softmax(m1(ids).logits[0, sl].float(), -1)
            fwd.append((l0.exp() * (l0 - l1)).sum().item())
            rev.append((l1.exp() * (l1 - l0)).sum().item())  # per-token reverse KL along base samples (diagnostic)
        t = torch.tensor(fwd), torch.tensor(rev)
        out[f"kl_fwd{suffix}"], out[f"kl_rev{suffix}"] = t[0].mean().item(), t[1].mean().item()
        out[f"kl_fwd{suffix}_se"] = (t[0].std() / len(fwd) ** 0.5).item()
        out[f"kl_rev{suffix}_se"] = (t[1].std() / len(rev) ** 0.5).item()
    sq = 0.0
    p0 = dict(m0.named_parameters())
    for name, p in m1.named_parameters():
        if name in p0:
            sq += (p.float() - p0[name].float()).pow(2).sum().item()
    out["l2_to_base"] = sq ** 0.5
    return out


# ---------------------------------------------------------------- lm-eval benchmarks
def stage_bench(a):
    import lm_eval
    from lm_eval.api.registry import get_model
    cuda = torch.cuda.is_available()
    backend = "vllm" if (a.backend in ("auto", "vllm") and cuda) else "hf"
    margs = f"pretrained={a.model},dtype={'bfloat16' if cuda else 'float32'}"
    if backend == "vllm":
        margs += f",gpu_memory_utilization={a.gpu_mem},max_model_len=2048,seed=0"
    lm = get_model(backend).create_from_arg_string(margs, {"batch_size": "auto"})
    tasks = a.tasks.split(",")
    chat = set(a.chat_tasks.split(","))
    groups = {}
    for t in tasks:  # one simple_evaluate per (chat template, limit) combination, all on the same loaded model
        key = (t in chat, a.mmlu_limit if t == "mmlu" else a.bench_limit)
        groups.setdefault(key, []).append(t)
    scores, items = {}, {}
    for (use_chat, limit), ts in groups.items():
        res = lm_eval.simple_evaluate(model=lm, tasks=ts, limit=limit or None, apply_chat_template=use_chat,
                                      log_samples=True, confirm_run_unsafe_code=True, bootstrap_iters=0)
        allres = {**res.get("groups", {}), **res["results"]}
        for t in ts:
            m = METRIC.get(t, "acc")
            r = allres.get(t, {})
            k = next((k for k in r if k.split(",")[0] == m), None)
            if k is None:
                print(f"WARNING: metric {m} not found for {t}: {sorted(r)}")
                continue
            scores[t] = float(r[k])
            vals = []
            for name, samples in res.get("samples", {}).items():
                if name == t or (t == "mmlu" and name.startswith("mmlu_")):
                    vals += [float(s[m]) for s in samples if m in s and isinstance(s[m], (int, float, bool))]
            items[t] = vals
    json.dump(items, open(side_file(a, "_bench_items.json"), "w"))
    return {"bench": scores}


# ---------------------------------------------------------------- driver
def run_stage(stage, a):
    if stage == "gsm8k":
        return eval_gsm8k(a)
    if stage == "klsamp":
        return stage_klsamp(a)
    if stage == "kl":
        if not a.force_kl and (os.path.abspath(a.model) == os.path.abspath(a.base) or a.model == a.base):
            return {"kl_fwd": 0.0, "kl_rev": 0.0, "l2_to_base": 0.0,
                    **({"kl_fwd_general": 0.0, "kl_rev_general": 0.0} if a.kl_general_prompts else {})}
        return stage_kl(a)
    if stage == "bench":
        return stage_bench(a)
    raise ValueError(stage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default=None)
    ap.add_argument("--test_prompts", default="data/gsm8k_test_prompts.jsonl")
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--chat_tasks", default=CHAT_TASKS)
    ap.add_argument("--bench_limit", type=int, default=0, help="examples per benchmark (0 = all)")
    ap.add_argument("--mmlu_limit", type=int, default=0, help="examples per MMLU SUBTASK (57 subtasks; 0 = all)")
    ap.add_argument("--n_gsm8k", type=int, default=0)
    ap.add_argument("--n_kl", type=int, default=300)
    ap.add_argument("--kl_general_prompts", default="", help="also measure KL on these (held-out general) prompts")
    ap.add_argument("--n_kl_general", type=int, default=200)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--gpu_mem", type=float, default=float(os.environ.get("EVAL_GPU_MEM", 0.5)))
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--force_kl", action="store_true", help="compute KL even if model == base (estimator check)")
    ap.add_argument("--skip", default="", help="comma list of {gsm8k,bench,kl} to skip")
    ap.add_argument("--isolate", type=int, default=-1, help="run each stage in a subprocess (-1: auto = on CUDA)")
    ap.add_argument("--_stage", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.model if os.path.isdir(a.model) else ".", "metrics.json")

    if a._stage:  # child process: one stage -> partial json
        res = run_stage(a._stage, a)
        json.dump(res, open(f"{a.out}.{a._stage}.partial", "w"))
        return

    skip = set(a.skip.split(","))
    stages = [s for s in STAGES if s not in skip and not (s == "klsamp" and "kl" in skip)]
    isolate = torch.cuda.is_available() if a.isolate < 0 else bool(a.isolate)
    out = {"model": a.model}
    for st in stages:
        part = f"{a.out}.{st}.partial"
        if not os.path.exists(part):
            if isolate:
                cmd = [sys.executable, os.path.abspath(__file__)] + sys.argv[1:] + ["--_stage", st]
                subprocess.run(cmd, check=True)
            else:
                json.dump(run_stage(st, a), open(part, "w"))
        r = json.load(open(part))
        out.update(r)
        print(st, {k: v for k, v in r.items()}, flush=True)
    if "bench" in out:
        out["prior_avg"] = sum(out["bench"].values()) / max(1, len(out["bench"]))
    out["protocol"] = protocol(a)
    json.dump(out, open(a.out, "w"), indent=1)
    for st in stages:
        os.remove(f"{a.out}.{st}.partial")
    print(json.dumps({k: v for k, v in out.items() if k != "protocol"}))


if __name__ == "__main__":
    main()
