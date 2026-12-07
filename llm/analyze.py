"""Collect metrics from runs/<group>/<run>[/checkpoint-*]/metrics.json and make the figures + summary table.

  python analyze.py --runs runs --base_metrics runs/base/metrics.json --out figs
"""
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(runs):
    pts = []
    for p in glob.glob(f"{runs}/**/metrics.json", recursive=True):
        m = json.load(open(p))
        rel = os.path.relpath(os.path.dirname(p), runs).split(os.sep)
        if rel[0] == "base" or rel[0].startswith("_") or "prior_avg" not in m:
            continue
        m["group"], m["run"] = rel[0], "/".join(rel[1:])
        pts.append(m)
    return pts


def frontier(xs, ys):
    """Upper-right Pareto frontier (maximise both)."""
    order = np.argsort(-np.asarray(xs))
    fx, fy, best = [], [], -np.inf
    for i in order:
        if ys[i] > best:
            fx.append(xs[i]); fy.append(ys[i]); best = ys[i]
    return fx[::-1], fy[::-1]


def prior_at(xs, ys, target):
    """Best prior score among checkpoints reaching new-task accuracy >= target (NaN if none)."""
    c = [y for x, y in zip(xs, ys) if x >= target]
    return max(c) if c else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--base_metrics", default="runs/base/metrics.json")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--target", type=float, default=0.0, help="matched GSM8K accuracy for comparisons (0 = auto)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = json.load(open(a.base_metrics))
    pts = load(a.runs)
    groups = sorted({p["group"] for p in pts})
    G = {g: [p for p in pts if p["group"] == g] for g in groups}
    tgt = a.target or round(base["gsm8k"] + 0.6 * (max(p["gsm8k"] for p in pts) - base["gsm8k"]), 3)

    main_groups = [g for g in groups if not g.startswith(("noise_", "mix_"))]
    # 1) Pareto frontiers (paper Fig. 2)
    plt.figure(figsize=(6, 4.5))
    for g in main_groups:
        xs = [p["gsm8k"] for p in G[g]]; ys = [p["prior_avg"] for p in G[g]]
        sc = plt.scatter(xs, ys, s=10, alpha=0.35)
        fx, fy = frontier(xs, ys)
        plt.plot(fx, fy, "-", color=sc.get_facecolor()[0], label=g)
    plt.scatter([base["gsm8k"]], [base["prior_avg"]], marker="*", s=150, c="k", label="base")
    plt.xlabel("GSM8K accuracy (new task)"); plt.ylabel("Avg. prior-benchmark score"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/pareto.png", dpi=150); plt.close()

    # 2) Forgetting vs forward KL (paper Fig. 3 middle / Fig. 11)
    kl = np.array([p["kl_fwd"] for p in pts]); drop = np.array([base["prior_avg"] - p["prior_avg"] for p in pts])
    coef = np.polyfit(kl, drop, 2); pred = np.polyval(coef, kl)
    r2 = 1 - ((drop - pred) ** 2).sum() / ((drop - drop.mean()) ** 2).sum()
    plt.figure(figsize=(6, 4.5))
    for g in main_groups + ["noise/mix runs"]:
        sel = G[g] if g in G else [p for p in pts if p["group"].startswith(("noise_", "mix_"))]
        if not sel:
            continue
        plt.scatter([p["kl_fwd"] for p in sel], [base["prior_avg"] - p["prior_avg"] for p in sel], s=12, label=g)
    if False:
        plt.scatter([p["kl_fwd"] for p in G[g]], [base["prior_avg"] - p["prior_avg"] for p in G[g]], s=12, label=g)
    xx = np.linspace(0, kl.max(), 100); plt.plot(xx, np.polyval(coef, xx), "k--", label=f"quadratic fit R²={r2:.2f}")
    plt.xlabel("E_x KL(π0 || π) on GSM8K test"); plt.ylabel("Drop in avg prior score"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/kl_vs_forgetting.png", dpi=150); plt.close()

    # 3) summary table at matched new-task accuracy
    rows = []
    for g in groups:
        xs = [p["gsm8k"] for p in G[g]]; ys = [p["prior_avg"] for p in G[g]]
        best = max(G[g], key=lambda p: p["gsm8k"])
        rows.append(dict(group=g, n=len(G[g]), best_gsm8k=best["gsm8k"], prior_at_best=best["prior_avg"],
                         kl_at_best=best["kl_fwd"], prior_at_target=prior_at(xs, ys, tgt)))
    # 4) Q2 noise and Q3 mixing curves (final checkpoint of each run)
    def final(g):
        c = [p for p in G.get(g, []) if "checkpoint-" not in p["run"]]
        return c[0] if c else None
    sft0 = [p for p in G.get("sft_gold", []) if "checkpoint-" not in p["run"]]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for kind, color in [("sft", "C0"), ("grpo", "C1")]:
        ps = sorted({float(g.split("_p")[1]) for g in groups if g.startswith(f"noise_{kind}_p")})
        if not ps:
            continue
        fs = [final(f"noise_{kind}_p{p}") for p in ps]
        ps, fs = [0.0] + ps, [None] + fs
        x = [p for p, f in zip(ps, fs) if f]; fs = [f for f in fs if f]
        for k, key in enumerate(["gsm8k", "prior_avg", "kl_fwd"]):
            ax[k].plot(x, [f[key] for f in fs], "o-", color=color, label=kind.upper())
    for k, t in enumerate(["GSM8K acc", "Avg prior score", "KL(π0||π)"]):
        ax[k].set_xlabel("noise rate p"); ax[k].set_title(t); ax[k].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/noise.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 4.5))
    for kind in ["ext", "self"]:
        ms = sorted({float(g.split("_m")[-1]) for g in groups if g.startswith(f"mix_{kind}_m")})
        fs = [(m, final(f"mix_{kind}_m{m}")) for m in ms]
        fs = [(m, f) for m, f in fs if f]
        if fs:
            plt.plot([m for m, _ in fs], [base["prior_avg"] - f["prior_avg"] for _, f in fs], "o-", label=f"SFT + {kind} general data")
    if "grpo" in G:
        gb = max(G["grpo"], key=lambda p: p["gsm8k"])
        plt.axhline(base["prior_avg"] - gb["prior_avg"], color="C3", ls="--", label="GRPO (no mixing)")
    plt.xlabel("fraction of general data in SFT mix"); plt.ylabel("Drop in avg prior score"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/mixing.png", dpi=150); plt.close()

    summary = dict(base=base, matched_target=tgt, kl_r2=r2, groups=rows)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"matched GSM8K target = {tgt:.3f}   (forgetting~KL quadratic R² = {r2:.3f})")
    print(f"{'group':28s} {'n':>3s} {'bestGSM':>8s} {'prior@best':>10s} {'KL@best':>8s} {'prior@target':>12s}")
    for r in rows:
        print(f"{r['group']:28s} {r['n']:3d} {r['best_gsm8k']:8.3f} {r['prior_at_best']:10.3f} {r['kl_at_best']:8.3f} {r['prior_at_target']:12.3f}")


if __name__ == "__main__":
    main()
