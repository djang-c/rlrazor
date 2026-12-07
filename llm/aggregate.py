"""Collect runs/**/metrics.json (+ train_args.json) into results/all_metrics.csv (PLAN §11.1).

  python llm/aggregate.py --runs runs --out results/all_metrics.csv
Fails if checkpoints were evaluated under different eval protocols (PLAN §0.3: never change the protocol midway).
"""
import argparse, csv, glob, json, os, re, sys

COLS = ["group", "run", "checkpoint_step", "seed", "method", "lr", "epochs", "data", "mix", "noise",
        "gsm8k", "format_rate", "mean_len", "kl_fwd", "kl_rev", "prior_avg",
        "hellaswag", "winogrande", "arc_challenge", "truthfulqa_mc2", "mmlu", "ifeval", "humaneval",
        "train_steps", "train_examples_seen",
        # extras beyond the plan's schema
        "gsm8k_strict", "trunc_rate", "kl_fwd_se", "kl_rev_se", "l2_to_base", "kl_fwd_general", "kl_rev_general",
        "path"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/all_metrics.csv")
    ap.add_argument("--allow_mixed_protocol", action="store_true")
    a = ap.parse_args()
    rows, protocols = [], {}
    for p in sorted(glob.glob(f"{a.runs}/**/metrics.json", recursive=True)):
        m = json.load(open(p))
        d = os.path.dirname(p)
        rel = os.path.relpath(d, a.runs).split(os.sep)
        group = rel[0]
        if group.startswith("_"):  # runs/_checks, runs/_pilot: sanity runs, not data points
            continue
        ck = re.match(r"checkpoint-(\d+)$", rel[-1])
        run_dir = os.path.dirname(d) if ck else d
        run = "/".join(rel[1:-1] if ck else rel[1:]) or group
        ta = json.load(open(f"{run_dir}/train_args.json")) if os.path.exists(f"{run_dir}/train_args.json") else {}
        if group == "base":
            step = 0
        elif ck:
            step = int(ck.group(1))
        else:
            step = ta.get("total_steps", "")
        method = ta.get("method", "base" if group == "base" else "")
        per_step = ta.get("bs") if method == "sft" else ta.get("prompts_per_step")
        bench = m.get("bench", {})
        row = dict(group=group, run=run, checkpoint_step=step, seed=ta.get("seed", ""), method=method,
                   lr=ta.get("lr", ""), epochs=ta.get("epochs", ""), data=os.path.basename(ta.get("data", "") or ""),
                   mix=ta.get("mix", 0.0) if method == "sft" else "", noise=ta.get("reward_noise", ""),
                   train_steps=step, train_examples_seen=(step * per_step) if (per_step and step != "") else "",
                   path=d)
        if method == "sft":
            mm = re.search(r"noise([\d.]+)\.jsonl", row["data"])
            row["noise"] = float(mm.group(1)) if mm else 0.0
        for k in COLS:
            if k in m and k not in row:
                row[k] = m[k]
            elif k in bench:
                row[k] = bench[k]
        rows.append(row)
        if "protocol" in m:
            protocols.setdefault(json.dumps(m["protocol"], sort_keys=True), []).append(d)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {len(rows)} rows to {a.out}")
    if len(protocols) > 1:
        print("ERROR: checkpoints were evaluated under different protocols:")
        for proto, ds in protocols.items():
            print(f"  {len(ds):4d} checkpoints, e.g. {ds[0]}: {proto}")
        if not a.allow_mixed_protocol:
            sys.exit(2)
    missing = [r["path"] for r in rows if r.get("prior_avg") in (None, "")]
    if missing:
        print(f"note: {len(missing)} rows lack benchmark scores (GSM8K/KL only)")


if __name__ == "__main__":
    main()
