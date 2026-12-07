"""Analyse toy results -> figures + results.json used in the report."""
import json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(_H, "results"); F = os.path.join(_H, "figs"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
TARGET = 0.95  # matched new-task (parity) accuracy for comparisons


def load(exp):
    p = f"{R}/{exp}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def by_tag(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["tag"]].append(r)
    return d


def points(runs):
    """All checkpoints (excluding step 0) as arrays."""
    P = [(h["par_acc"], h["fa_acc"], h["fkl"], h["rkl"], h["tv"]) for r in runs for h in r["hist"][1:]]
    return np.array(P)


def frontier(x, y):
    o = np.argsort(-x); fx, fy, b = [], [], -1
    for i in o:
        if y[i] > b:
            fx.append(x[i]); fy.append(y[i]); b = y[i]
    return np.array(fx[::-1]), np.array(fy[::-1])


def fa_at(runs, target=TARGET):
    """Per seed: best Fashion acc over (lr, checkpoint) with parity acc >= target; return mean, std over seeds, n_ok."""
    seeds = defaultdict(list)
    for r in runs:
        seeds[r["seed"]].append(r)
    vals = []
    for s, rs in seeds.items():
        c = [h["fa_acc"] for r in rs for h in r["hist"][1:] if h["par_acc"] >= target]
        if c:
            vals.append(max(c))
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"), float("nan"), 0)


def best_acc(runs):
    return float(np.mean([max(h["par_acc"] for h in r["hist"]) for r in runs]))


def final_best(runs):
    """For each seed, the lr whose final checkpoint has highest parity acc; report its final metrics (mean over seeds)."""
    seeds = defaultdict(list)
    for r in runs:
        seeds[r["seed"]].append(r)
    fin = [max(rs, key=lambda r: r["hist"][-1]["par_acc"])["hist"][-1] for rs in seeds.values()]
    return {k: float(np.mean([f[k] for f in fin])) for k in ["par_acc", "fa_acc", "fkl", "rkl", "tv"]}


def r2_quad(x, y):
    c = np.polyfit(x, y, 2); p = np.polyval(c, x)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), c


out = {}
NAMES = {"sft1": "SFT (even→0, odd→1)", "sft2": "SFT (even→{0,4}, odd→{1,5})", "oracle": "SFT on oracle min-KL labels",
         "oracle_soft": "SFT on oracle soft targets", "self": "Self-SFT (1 own correct answer)",
         "self_k8": "Self-SFT (8 own correct answers)", "grpo": "GRPO", "grpo_kl": "GRPO + KL(0.1)",
         "reinforce10": "1-0 REINFORCE (online self-SFT)"}
COL = {"sft1": "#d62728", "sft2": "#ff7f0e", "oracle": "#2ca02c", "oracle_soft": "#98df8a", "self": "#9467bd",
       "self_k8": "#c5b0d5", "grpo": "#1f77b4", "grpo_kl": "#17becf", "reinforce10": "#8c564b"}

# ---------------- main + Q1 ----------------
for exp in ["main", "small"]:
    rows = load(exp)
    if not rows:
        continue
    T = by_tag(rows); base = rows[0]["base"]
    res = {"base": base, "methods": {}}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    allP = []
    for tag in [t for t in NAMES if t in T]:
        P = points(T[tag]); allP.append(P)
        fx, fy = frontier(P[:, 0], P[:, 1])
        ax[0].scatter(P[:, 0], P[:, 1], s=3, alpha=0.15, color=COL[tag])
        ax[0].plot(fx, fy, "-", color=COL[tag], label=NAMES[tag], lw=1.6)
        ax[1].scatter(P[:, 2], base["fa_acc"] - P[:, 1], s=3, alpha=0.3, color=COL[tag], label=NAMES[tag])
        ax[2].scatter(P[:, 2], P[:, 0], s=3, alpha=0.3, color=COL[tag])
        m, s, n = fa_at(T[tag])
        res["methods"][tag] = dict(name=NAMES[tag], fa_at_target=m, fa_at_target_sd=s, seeds_reaching=n,
                                   best_par=best_acc(T[tag]), final_best=final_best(T[tag]))
    A = np.concatenate(allP)
    r2, c = r2_quad(A[:, 2], base["fa_acc"] - A[:, 1])
    res["r2"] = {"fkl": r2, "rkl": r2_quad(A[:, 3], base["fa_acc"] - A[:, 1])[0],
                 "tv": r2_quad(A[:, 4], base["fa_acc"] - A[:, 1])[0]}
    xx = np.linspace(0, A[:, 2].max(), 200)
    ax[1].plot(xx, np.polyval(c, xx), "k--", lw=1, label=f"quadratic fit, R²={r2:.2f}")
    ax[0].scatter([base["par_acc"]], [base["fa_acc"]], marker="*", s=120, c="k", zorder=5, label="base")
    ax[0].set_xlabel("ParityMNIST accuracy (new task)"); ax[0].set_ylabel("FashionMNIST accuracy (prior task)")
    ax[0].set_xlim(base["par_acc"] - 0.01, 1.0); ax[0].legend(fontsize=6.5, loc="lower left")
    ax[0].set_title("Learning–forgetting frontier")
    ax[1].set_xlabel("E KL(π0 || π) on new task"); ax[1].set_ylabel("Drop in FashionMNIST accuracy")
    ax[1].set_xscale("symlog", linthresh=0.5); ax[1].legend(fontsize=6.5, markerscale=3); ax[1].set_title("Forgetting vs KL")
    ax[2].set_xlabel("E KL(π0 || π) on new task"); ax[2].set_ylabel("ParityMNIST accuracy"); ax[2].set_xscale("symlog", linthresh=0.5)
    ax[2].set_title("KL spent per unit of new-task gain")
    plt.tight_layout(); plt.savefig(f"{F}/{exp}.png", dpi=160); plt.close()
    out[exp] = res

# ---------------- Q2 noise ----------------
rows = load("noise")
if rows:
    T = by_tag(rows); base = rows[0]["base"]; res = {"base": base, "curves": {}}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for m, lab in [("sft1", "SFT (fixed labels), wrong-parity label noise"), ("oracle", "SFT (oracle labels), wrong-parity label noise"),
                   ("self", "Self-SFT, wrong-parity label noise"), ("grpo", "GRPO, reward-flip noise")]:
        ps = sorted({float(t.split("_n")[1]) for t in T if t.startswith(m + "_n")})
        cur = []
        for p in ps:
            fb = final_best(T[f"{m}_n{p}"]); fat = fa_at(T[f"{m}_n{p}"], 0.93)
            cur.append(dict(p=p, **fb, fa_at93=fat[0], seeds93=fat[2], best_par=best_acc(T[f"{m}_n{p}"])))
        res["curves"][m] = cur
        x = [c["p"] for c in cur]
        ax[0].plot(x, [c["par_acc"] for c in cur], "o-", color=COL[m], label=lab)
        ax[1].plot(x, [c["fa_acc"] for c in cur], "o-", color=COL[m])
        ax[2].plot(x, [c["fkl"] for c in cur], "o-", color=COL[m])
    ax[0].axhline(base["par_acc"], color="gray", ls=":", lw=1); ax[1].axhline(base["fa_acc"], color="gray", ls=":", lw=1)
    for k, t in enumerate(["New-task accuracy (final, best lr)", "Prior-task accuracy at that checkpoint", "KL(π0||π)"]):
        ax[k].set_title(t); ax[k].set_xlabel("noise rate p")
    ax[2].set_yscale("symlog", linthresh=0.5); ax[0].legend(fontsize=6.5)
    plt.tight_layout(); plt.savefig(f"{F}/noise.png", dpi=160); plt.close()
    out["noise"] = res

# ---------------- Q3 mixing ----------------
rows = load("mix")
if rows:
    T = by_tag(rows); base = rows[0]["base"]; res = {"base": base, "curves": {}}
    g = fa_at(T["grpo"]); res["grpo_fa_at_target"] = g
    plt.figure(figsize=(6.2, 4))
    for kind, lab, col in [("gt", "SFT + replayed general data (true labels)", "#d62728"),
                           ("distill", "SFT + general data labelled by base model", "#9467bd")]:
        ms = sorted({float(t.split("_mix")[1].split("_")[0]) for t in T if t.startswith("sft1_mix") and (t.endswith(kind) or t.startswith("sft1_mix0.0_"))})
        cur = []
        for mx in ms:
            tag = f"sft1_mix{mx}_{kind}" if mx > 0 else "sft1_mix0.0_gt"
            if tag not in T:
                continue
            m_, s_, n_ = fa_at(T[tag]); cur.append(dict(mix=mx, fa=m_, sd=s_, n=n_, best_par=best_acc(T[tag])))
        res["curves"][kind] = cur
        plt.errorbar([c["mix"] for c in cur], [c["fa"] for c in cur], yerr=[c["sd"] for c in cur], fmt="o-", color=col, label=lab, capsize=2)
    plt.axhline(g[0], color="#1f77b4", ls="--", label=f"GRPO, no mixing ({g[0]:.3f})")
    plt.axhline(base["fa_acc"], color="gray", ls=":", label=f"base model ({base['fa_acc']:.3f})")
    plt.xlabel("fraction of each SFT batch that is general (FashionMNIST) data")
    plt.ylabel(f"Prior-task acc. at new-task acc. ≥ {TARGET:.2f}"); plt.legend(fontsize=7); plt.title("How much replay closes the gap?")
    plt.tight_layout(); plt.savefig(f"{F}/mix.png", dpi=160); plt.close()
    out["mix"] = res

json.dump(out, open(f"{F}/results.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
