"""Build all training datasets.

  python make_data.py gsm8k   --out data                 # GSM8K prompts + gold-solution SFT targets + label-noise variants
  python make_data.py self    --out data --model M       # Q1: rejection-sampled SFT data from the model's OWN correct answers
  python make_data.py teacher --out data --model T       # optional: SFT targets from a stronger teacher (like the paper's R1/GPT-4o)
  python make_data.py general --out data --source yahma/alpaca-cleaned --n 20000   # Q3: external general data
  python make_data.py general_self --out data --model M  # Q3 variant: base model's own answers to the general prompts
  python make_data.py matched --out data                 # Q1 control: gold labels on exactly the prompts keep1 covers
  python make_data.py check   --out data                 # contamination guard + data/STATS.md

Every SFT file uses TRL's conversational prompt/completion format:
  {"prompt": [system,user], "completion": [{"role":"assistant","content":...}], "gold": "42"}
"""
import argparse, glob, json, os, random, urllib.request
from collections import Counter
from common import (chat_prompt, corrupt_answer, gsm8k_gold, gsm8k_solution_to_target, is_correct,
                    read_jsonl, write_jsonl, normalize_num)

RAW = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{}.jsonl"


def load_gsm8k(split, cache):
    p = os.path.join(cache, f"gsm8k_raw_{split}.jsonl")
    if not os.path.exists(p):
        try:
            urllib.request.urlretrieve(RAW.format(split), p)
        except Exception:
            from datasets import load_dataset
            write_jsonl(list(load_dataset("openai/gsm8k", "main", split=split)), p)
    return read_jsonl(p)


def cmd_gsm8k(a):
    for split in ["train", "test"]:
        rows = load_gsm8k(split, a.out)
        write_jsonl([{"prompt": chat_prompt(r["question"]), "gold": gsm8k_gold(r["answer"])} for r in rows],
                    f"{a.out}/gsm8k_{split}_prompts.jsonl")
    train = load_gsm8k("train", a.out)
    sft = [{"prompt": chat_prompt(r["question"]),
            "completion": [{"role": "assistant", "content": gsm8k_solution_to_target(r["answer"])}],
            "gold": gsm8k_gold(r["answer"])} for r in train]
    write_jsonl(sft, f"{a.out}/sft_gold.jsonl")
    # Q2 label noise: a fraction p of examples get a WRONG final answer (reasoning kept, last line changed)
    for p in [0.1, 0.2, 0.3, 0.4]:
        rng = random.Random(int(p * 1000))
        noisy = []
        for r, s in zip(train, sft):
            s = dict(s)
            if rng.random() < p:
                w = corrupt_answer(s["gold"], rng)
                body = s["completion"][0]["content"].rsplit("\n", 1)[0]
                s["completion"] = [{"role": "assistant", "content": f"{body}\nThe final answer is \\boxed{{{w}}}."}]
                s["noisy"] = True
            noisy.append(s)
        write_jsonl(noisy, f"{a.out}/sft_gold_noise{p}.jsonl")
    print(f"wrote {len(sft)} SFT rows + prompts + noise variants to {a.out}")


def _rejection_sample(a, prompts_file, out_file, k, keep, temperature, max_tokens):
    from gen import Generator
    rows = read_jsonl(prompts_file)
    if a.limit:
        rows = rows[:a.limit]
    g = Generator(a.model, backend=a.backend, max_model_len=a.max_model_len)
    outs = g.generate([r["prompt"] for r in rows], n=k, temperature=temperature, max_tokens=max_tokens, seed=a.seed)
    data, solved, per = [], 0, Counter()
    for r, cands in zip(rows, outs):
        good = []
        for c in cands:
            if is_correct(c, r["gold"]) and c not in good:
                good.append(c)
        solved += bool(good)
        per[len(good[:keep])] += 1
        for c in good[:keep]:
            data.append({"prompt": r["prompt"], "completion": [{"role": "assistant", "content": c}], "gold": r["gold"]})
    write_jsonl(data, out_file)
    print(f"{out_file}: {len(data)} rows; {solved}/{len(rows)} prompts solved at least once (k={k}); keep-dist {dict(per)}")


def cmd_self(a):
    # keep=1 mirrors the paper's annotation protocol (one correct response per prompt);
    # keep=4 covers more of pi0(.|correct), i.e. closer to the KL-minimal 'oracle' distribution.
    # One sampling pass (k samples per prompt) serves every `keep` value.
    from gen import Generator
    rows = read_jsonl(a.prompts or f"{a.out}/gsm8k_train_prompts.jsonl")
    if a.limit:
        rows = rows[:a.limit]
    g = Generator(a.model, backend=a.backend, max_model_len=a.max_model_len, seed=a.seed)
    outs = g.generate([r["prompt"] for r in rows], n=a.k, temperature=a.temperature, max_tokens=a.max_tokens,
                      seed=a.seed)
    stats = {}
    for keep in a.keep:
        data, solved, per, lens = [], 0, Counter(), []
        for r, cands in zip(rows, outs):
            good = []
            for c in cands:
                if is_correct(c, r["gold"]) and c not in good:
                    good.append(c)
            solved += bool(good)
            per[len(good[:keep])] += 1
            for c in good[:keep]:
                lens.append(len(c))
                data.append({"prompt": r["prompt"], "completion": [{"role": "assistant", "content": c}], "gold": r["gold"]})
        path = f"{a.out}/{a.name or 'sft_self'}_keep{keep}.jsonl"
        write_jsonl(data, path)
        stats[os.path.basename(path)] = dict(rows=len(data), prompts=len(rows), solved_frac=solved / len(rows),
                                             mean_correct_per_prompt=len(data) / len(rows),
                                             mean_chars=sum(lens) / max(1, len(lens)), keep_dist=dict(per), k=a.k)
        print(f"{path}: {len(data)} rows; {solved}/{len(rows)} prompts solved at least once (k={a.k}); keep-dist {dict(per)}")
    _merge_stats(a.out, stats)


def cmd_matched(a):
    """sft_gold_matched.jsonl: gold-label rows for exactly the prompts that sft_self_keep1 covers (PLAN §7, §10 E2)."""
    keep1 = read_jsonl(f"{a.out}/sft_self_keep1.jsonl")
    keys = {r["prompt"][-1]["content"] for r in keep1}
    gold = [r for r in read_jsonl(f"{a.out}/sft_gold.jsonl") if r["prompt"][-1]["content"] in keys]
    write_jsonl(gold, f"{a.out}/sft_gold_matched.jsonl")
    _merge_stats(a.out, {"sft_gold_matched.jsonl": dict(rows=len(gold), keep1_rows=len(keep1))})
    print(f"sft_gold_matched: {len(gold)} rows (keep1 has {len(keep1)})")


def _merge_stats(out, d):
    p = f"{out}/stats.json"
    s = json.load(open(p)) if os.path.exists(p) else {}
    s.update(d)
    json.dump(s, open(p, "w"), indent=1)


def cmd_check(a):
    """Contamination guard (exact + whitespace/case-normalised match of GSM8K test questions) and data/STATS.md."""
    norm = lambda t: " ".join(t.lower().split())
    test = {norm(r["question"]) for r in load_gsm8k("test", a.out)}
    bad = []
    lines = ["# data/STATS.md (generated by `make_data.py check`)", "", "| file | rows | test-question hits |", "|---|---|---|"]
    for f in sorted(glob.glob(f"{a.out}/*.jsonl")):
        name = os.path.basename(f)
        if "test" in name:
            continue
        rows = read_jsonl(f)
        hits = 0
        for r in rows:
            if "prompt" in r and isinstance(r["prompt"], list):
                q = r["prompt"][-1]["content"]
            else:
                q = r.get("question", "")
            hits += norm(q) in test
        bad += [name] * bool(hits)
        lines.append(f"| {name} | {len(rows)} | {hits} |")
    s = json.load(open(f"{a.out}/stats.json")) if os.path.exists(f"{a.out}/stats.json") else {}
    lines += ["", "## builder stats", "", "```json", json.dumps(s, indent=1), "```"]
    open(f"{a.out}/STATS.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if bad:
        raise SystemExit(f"CONTAMINATION: GSM8K test questions found in {sorted(set(bad))}")


def cmd_teacher(a):
    _rejection_sample(a, f"{a.out}/gsm8k_train_prompts.jsonl", f"{a.out}/sft_teacher.jsonl", a.k, 1, 0.7, a.max_tokens)


def cmd_general(a):
    from datasets import load_dataset
    if a.source.endswith(".jsonl"):
        rows = read_jsonl(a.source)
    else:
        rows = list(load_dataset(a.source, split="train"))
    rng = random.Random(0)
    rng.shuffle(rows)
    out = []
    for r in rows:
        if "messages" in r:  # chat-format datasets (e.g. smoltalk, tulu)
            msgs = r["messages"]
            if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
                continue
            prompt, comp = msgs[:-1], msgs[-1]["content"]
        else:  # alpaca-style
            q = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
            prompt, comp = [{"role": "user", "content": q}], r["output"]
        if not comp.strip() or len(comp) > 4000:
            continue
        out.append({"prompt": prompt, "completion": [{"role": "assistant", "content": comp}]})
        if len(out) >= a.n + a.n_heldout:
            break
    write_jsonl(out[:a.n], f"{a.out}/general_ext.jsonl")
    # held-out general prompts (never trained on) for the optional "KL on general prompts" predictor (PLAN §9.3)
    write_jsonl([{"prompt": r["prompt"]} for r in out[a.n:]], f"{a.out}/general_heldout_prompts.jsonl")
    lens = sorted(len(r["completion"][0]["content"]) for r in out[:a.n])
    _merge_stats(a.out, {"general_ext.jsonl": dict(rows=len(lens), source=a.source, chars_p10=lens[len(lens) // 10],
                         chars_median=lens[len(lens) // 2], chars_p90=lens[9 * len(lens) // 10]),
                         "general_heldout_prompts.jsonl": dict(rows=len(out) - a.n)})
    print(f"wrote {len(lens)} general rows + {len(out) - a.n} held-out prompts")


def cmd_general_self(a):
    from gen import Generator
    rows = read_jsonl(f"{a.out}/general_ext.jsonl")
    if a.limit:
        rows = rows[:a.limit]
    g = Generator(a.model, backend=a.backend, max_model_len=a.max_model_len, seed=a.seed)
    outs = g.generate([r["prompt"] for r in rows], n=1, temperature=0.7, max_tokens=a.max_tokens, seed=a.seed)
    write_jsonl([{"prompt": r["prompt"], "completion": [{"role": "assistant", "content": o[0]}]}
                 for r, o in zip(rows, outs) if o[0].strip()], f"{a.out}/general_self.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gsm8k", "self", "teacher", "general", "general_self", "matched", "check"])
    ap.add_argument("--out", default="data")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--keep", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_model_len", type=int, default=2048)
    ap.add_argument("--source", default="yahma/alpaca-cleaned")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n_heldout", type=int, default=300)
    ap.add_argument("--prompts", default="", help="self: prompt file (default <out>/gsm8k_train_prompts.jsonl)")
    ap.add_argument("--name", default="", help="self: output file stem (default sft_self)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a)
