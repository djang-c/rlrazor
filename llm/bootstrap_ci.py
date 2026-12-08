"""Paired bootstrap CIs for every evaluated model vs the base model (same benchmark items, resampled together).

  python llm/bootstrap_ci.py --runs runs_fast --out results/fast_ci.csv
  python llm/bootstrap_ci.py --runs runs_fast --pairs A:B C:D --pairs_out results/fast_ci_pairs.csv   # A minus B, paired

d_prior: change in prior_avg (mean over the 6 benchmark scores; items resampled within each task), d_gsm8k: change in
GSM8K accuracy (1319 test items). 95% percentile intervals from B paired resamples. A final model whose metrics were
copied from its last checkpoint uses that checkpoint's per-item files.
"""
import argparse, csv, glob, json, os
import numpy as np


def items(d):
    m = json.load(open(f"{d}/metrics.json"))
    src = os.path.join(d, m["copied_from"]) if m.get("copied_from") else d
    b = f"{src}/metrics_bench_items.json"
    g = f"{src}/metrics_gsm8k_outputs.jsonl"
    bench = json.load(open(b)) if os.path.exists(b) else None
    gsm = np.array([float(json.loads(l)["correct"]) for l in open(g)]) if os.path.exists(g) else None
    return m, bench, gsm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_fast")
    ap.add_argument("--out", default="results/fast_ci.csv")
    ap.add_argument("--B", type=int, default=4000)
    ap.add_argument("--pairs", nargs="*", default=[], help="run_dir_A:run_dir_B (relative to --runs): CI of A - B")
    ap.add_argument("--pairs_out", default="results/fast_ci_pairs.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    _, bb, bg = items(f"{a.runs}/base")
    tasks = sorted(bb)
    idx = {t: rng.integers(0, len(bb[t]), size=(a.B, len(bb[t]))) for t in tasks}
    gidx = rng.integers(0, len(bg), size=(a.B, len(bg)))
    rows = []
    for mp in sorted(glob.glob(f"{a.runs}/**/metrics.json", recursive=True)):
        d = os.path.dirname(mp)
        if d == f"{a.runs}/base":
            continue
        m, rb, rg = items(d)
        row = {"path": d, "gsm8k": m["gsm8k"], "prior_avg": m.get("prior_avg")}
        if rb and all(len(rb.get(t, [])) == len(bb[t]) for t in tasks):
            diff = np.mean([(np.array(rb[t]) - np.array(bb[t]))[idx[t]].mean(1) for t in tasks], axis=0)
            point = np.mean([np.mean(rb[t]) - np.mean(bb[t]) for t in tasks])
            row.update(d_prior=point, d_prior_lo=np.percentile(diff, 2.5), d_prior_hi=np.percentile(diff, 97.5))
        if rg is not None and len(rg) == len(bg):
            diff = (rg - bg)[gidx].mean(1)
            row.update(d_gsm8k=(rg - bg).mean(), d_gsm8k_lo=np.percentile(diff, 2.5), d_gsm8k_hi=np.percentile(diff, 97.5))
        rows.append(row)
    keys = ["path", "gsm8k", "prior_avg", "d_prior", "d_prior_lo", "d_prior_hi", "d_gsm8k", "d_gsm8k_lo", "d_gsm8k_hi"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
    print(f"wrote {a.out}: {len(rows)} models")
    if a.pairs:
        prs = []
        for pr in a.pairs:
            A, B = pr.split(":")
            _, ab, ag = items(f"{a.runs}/{A}"); _, bb2, bg2 = items(f"{a.runs}/{B}")
            dp = np.mean([(np.array(ab[t]) - np.array(bb2[t]))[idx[t]].mean(1) for t in tasks], axis=0)
            dg = (ag - bg2)[gidx].mean(1)
            prs.append(dict(a=A, b=B, d_prior=np.mean([np.mean(ab[t]) - np.mean(bb2[t]) for t in tasks]),
                            d_prior_lo=np.percentile(dp, 2.5), d_prior_hi=np.percentile(dp, 97.5),
                            d_gsm8k=(ag - bg2).mean(), d_gsm8k_lo=np.percentile(dg, 2.5), d_gsm8k_hi=np.percentile(dg, 97.5)))
        with open(a.pairs_out, "w", newline="") as f:
            w = csv.DictWriter(f, list(prs[0])); w.writeheader()
            for r in prs:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
        print(f"wrote {a.pairs_out}: {len(prs)} pairs")


if __name__ == "__main__":
    main()
