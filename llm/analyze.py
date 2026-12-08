"""Figures + summary for the RL's Razor reproduction (PLAN §11), from runs/<group>/<run>[/checkpoint-N]/metrics.json.

  python analyze.py --runs runs --base_metrics runs/base/metrics.json --out figs

Definitions (PLAN §10-11):
  * a run's trajectory = base model (step 0) followed by its checkpoints in step order; "prior at accuracy a" is read
    off that trajectory by linear interpolation at the first crossing of a (NaN if the run never reaches a).
  * Q1: prior at the matched target accuracy per method; self-SFT "closes X% of the forgetting gap" between the SFT
    reference and GRPO: X = (prior_self - prior_sft) / (prior_grpo - prior_sft).
  * Q2: per noise rate p (p=0 = the clean reference runs): best GSM8K, prior and KL at that checkpoint, and prior at a
    fixed accuracy (base + --fixed_gain).
  * Q3: forgetting (base prior - prior) at an accuracy every mix run and GRPO reach, vs mix fraction m (m=0 = SFT
    reference); answer = smallest m whose forgetting is <= GRPO's at that accuracy.
  * Seeds: runs named <config>_s<k> are pooled with <config>; tables report the mean and (if >1 seed) the SD.
The SFT reference for Q1-Q3 is --sft_ref (default auto: the sft_teacher or sft_gold run with the best GSM8K at any
checkpoint: same rule as run_fast.sh). Duplicate final points (metrics copied from the last
checkpoint, marked "copied_from") are skipped.
"""
import argparse, glob, json, math, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAN = float("nan")


def load(runs):
    pts = []
    for p in glob.glob(f"{runs}/**/metrics.json", recursive=True):
        m = json.load(open(p))
        rel = os.path.relpath(os.path.dirname(p), runs).split(os.sep)
        if rel[0] == "base" or rel[0].startswith("_") or "prior_avg" not in m or m.get("copied_from"):
            continue
        ck = re.match(r"checkpoint-(\d+)$", rel[-1])
        run_dir = os.path.dirname(os.path.dirname(p)) if ck else os.path.dirname(p)
        ta = {}
        if os.path.exists(f"{run_dir}/train_args.json"):
            ta = json.load(open(f"{run_dir}/train_args.json"))
        step = int(ck.group(1)) if ck else ta.get("total_steps", 10 ** 9)
        run = "/".join(rel[1:-1] if ck else rel[1:])
        m.update(group=rel[0], run=run, config=re.sub(r"_s\d+$", "", run), step=step, key=f"{rel[0]}/{run}")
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


def traj(run_pts, base):
    return [dict(gsm8k=base["gsm8k"], prior_avg=base["prior_avg"], kl_fwd=0.0, step=0)] + sorted(run_pts, key=lambda p: p["step"])


def at_acc(run_pts, base, acc, key="prior_avg"):
    """Value of `key` where the run's trajectory first reaches accuracy `acc` (linear interpolation)."""
    t = traj(run_pts, base)
    if t[0]["gsm8k"] >= acc:
        return t[0][key]
    for a, b in zip(t, t[1:]):
        if b["gsm8k"] >= acc > a["gsm8k"]:
            w = (acc - a["gsm8k"]) / (b["gsm8k"] - a["gsm8k"])
            return a[key] + w * (b[key] - a[key])
    return NAN


def mean_sd(vals):
    v = [x for x in vals if not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return NAN, NAN, 0
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else NAN), len(v)


def fmt(m, sd=NAN, n=1):
    if isinstance(m, float) and math.isnan(m):
        return "n/a"
    return f"{m:.3f}" + (f"±{sd:.3f}" if n > 1 and not math.isnan(sd) else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--base_metrics", default="runs/base/metrics.json")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--target", type=float, default=0.0, help="matched GSM8K accuracy (0 = auto)")
    ap.add_argument("--fixed_gain", type=float, default=0.05, help="Q2 fixed accuracy = base + this")
    ap.add_argument("--sft_ref", default="auto", help="group/config of the SFT reference, e.g. sft_teacher/lr5e-5")
    ap.add_argument("--grpo_ref", default="grpo/lr2e-6")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = json.load(open(a.base_metrics))
    pts = load(a.runs)
    groups = sorted({p["group"] for p in pts})
    G = {g: [p for p in pts if p["group"] == g] for g in groups}
    runs = {}
    for p in pts:
        runs.setdefault(p["key"], []).append(p)
    def seeds_of(group_config):   # all runs (seeds) of a config: list of point-lists
        g, c = group_config.split("/", 1)
        return [v for k, v in runs.items() if v[0]["group"] == g and v[0]["config"] == c]

    if a.sft_ref == "auto":
        best = {k: max(p["gsm8k"] for p in v) for k, v in runs.items()
                if k.split("/")[0] in ("sft_teacher", "sft_gold") and not re.search(r"_s\d+$", k)}
        a.sft_ref = max(best, key=best.get)
    sft_group, sft_cfg = a.sft_ref.split("/", 1)
    qlr = sft_cfg.split("_")[0]
    grpo_group, grpo_cfg = a.grpo_ref.split("/", 1)

    main_groups = [g for g in groups if not g.startswith(("noise_", "mix_"))]
    main_pts = [p for p in pts if p["group"] in main_groups]
    tgt = a.target or round(base["gsm8k"] + 0.6 * (max(p["gsm8k"] for p in main_pts) - base["gsm8k"]), 3)
    summary = dict(base={k: base[k] for k in ("gsm8k", "prior_avg") if k in base}, sft_ref=a.sft_ref,
                   grpo_ref=a.grpo_ref, matched_target=tgt)

    # 1) Pareto frontiers (paper Fig. 2), main groups
    plt.figure(figsize=(6.5, 4.8))
    for g in main_groups:
        xs = [p["gsm8k"] for p in G[g]]; ys = [p["prior_avg"] for p in G[g]]
        color = f"C{main_groups.index(g) % 10}"
        for mk, sel in [("o", lambda c: not c.startswith("lr5e-5")), ("^", lambda c: c.startswith("lr5e-5"))]:
            q = [p for p in G[g] if sel(p["config"])]
            if q:
                plt.scatter([p["gsm8k"] for p in q], [p["prior_avg"] for p in q], s=14, alpha=0.45, marker=mk, color=color)
        fx, fy = frontier(xs, ys)
        plt.plot(fx, fy, "-", color=color, label=g)
    plt.scatter([base["gsm8k"]], [base["prior_avg"]], marker="*", s=150, c="k", label="base", zorder=5)
    plt.axvline(tgt, color="gray", ls=":", lw=1, label=f"matched target {tgt:.3f}")
    plt.scatter([], [], marker="o", color="gray", s=14, label="LR ≤ 1e-5 (SFT) / 2e-6 (GRPO)")
    plt.scatter([], [], marker="^", color="gray", s=14, label="LR 5e-5 (SFT)")
    plt.title("all checkpoints; lines = Pareto frontier per group", fontsize=9)
    plt.xlabel("GSM8K accuracy (new task)"); plt.ylabel("Avg. prior-benchmark score"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/pareto.png", dpi=150); plt.close()

    # 2) Forgetting vs forward KL (paper Fig. 3 middle), every unique point. Two KLs: on new-task (GSM8K test) prompts,
    # the paper's predictor, and on held-out general prompts. Quadratic-fit R² and Spearman rank correlation for each.
    from scipy.stats import spearmanr
    kls = [("kl_fwd", "E_x KL(π0 || π) on GSM8K test prompts"), ("kl_fwd_general", "E_x KL(π0 || π) on held-out general prompts")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    kl_fit = {}
    for ax, (col, xlabel) in zip(axes, kls):
        sel_pts = [p for p in pts if isinstance(p.get(col), (int, float)) and not math.isnan(p[col])]
        kl = np.array([p[col] for p in sel_pts]); drop = np.array([base["prior_avg"] - p["prior_avg"] for p in sel_pts])
        r2 = rho = NAN
        if len(sel_pts) >= 4:
            coef = np.polyfit(kl, drop, 2); pred = np.polyval(coef, kl)
            r2 = float(1 - ((drop - pred) ** 2).sum() / ((drop - drop.mean()) ** 2).sum())
            rho = float(spearmanr(kl, drop).statistic)
        kl_fit[col] = dict(r2_quadratic=r2, spearman=rho, n_points=len(sel_pts))
        for g in main_groups + ["noise_*", "mix_*"]:
            sel = [p for p in sel_pts if (p["group"].startswith(g[:-1]) if g.endswith("*") else p["group"] == g)]
            if sel:
                ax.scatter([p[col] for p in sel], [base["prior_avg"] - p["prior_avg"] for p in sel], s=12, label=g)
        if not math.isnan(r2):
            xx = np.linspace(0, kl.max(), 100)
            ax.plot(xx, np.polyval(coef, xx), "k--", label=f"quadratic fit R²={r2:.2f}, Spearman ρ={rho:.2f}")
        ax.set_xlabel(xlabel); ax.set_ylabel("Drop in avg prior score"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/kl_vs_forgetting.png", dpi=150); plt.close()
    r2 = kl_fit["kl_fwd"]["r2_quadratic"]
    summary["kl_fit"] = kl_fit; summary["kl_r2_quadratic"] = r2; summary["n_points"] = len(pts)

    # 3) per-config table (main groups) + Q1 gap closed, at the matched target
    rows = []
    for g in main_groups:
        for c in sorted({p["config"] for p in G[g]}):
            ss = seeds_of(f"{g}/{c}")
            bests = [max(s, key=lambda p: p["gsm8k"]) for s in ss]
            r = dict(config=f"{g}/{c}", seeds=len(ss))
            for name, vals in [("best_gsm8k", [b["gsm8k"] for b in bests]), ("prior_at_best", [b["prior_avg"] for b in bests]),
                               ("kl_at_best", [b["kl_fwd"] for b in bests]),
                               ("prior_at_target", [at_acc(s, base, tgt) for s in ss]),
                               ("kl_at_target", [at_acc(s, base, tgt, "kl_fwd") for s in ss])]:
                r[name], r[name + "_sd"], _ = mean_sd(vals)
            rows.append(r)
    summary["configs"] = rows
    R = {r["config"]: r for r in rows}
    ps, pg = R.get(a.sft_ref, {}).get("prior_at_target", NAN), R.get(a.grpo_ref, {}).get("prior_at_target", NAN)
    q1 = []
    for r in rows:
        if r["config"].startswith(("sft_self", "rft_online")) and not any(math.isnan(x) for x in (ps, pg, r["prior_at_target"])) and pg != ps:
            q1.append(dict(config=r["config"], gap_closed=(r["prior_at_target"] - ps) / (pg - ps)))
    summary["q1_gap_closed"] = q1

    # 4) Q2 noise: p=0 is the clean SFT reference / GRPO reference
    fixed = base["gsm8k"] + a.fixed_gain
    # one curve per SFT LR that has noise runs (p=0: the SFT reference data at that LR), plus GRPO
    q2 = {"fixed_accuracy": fixed}
    nlrs = sorted({p["config"] for p in pts if p["group"].startswith("noise_sft_p")}, key=lambda c: c != qlr)
    curves = [(f"sft_{lr}" if lr != qlr else "sft", f"{sft_group}/{lr}", "noise_sft", lr) for lr in nlrs or [qlr]]
    curves.append(("grpo", a.grpo_ref, "noise_grpo", grpo_cfg.split("_")[0]))
    for kind, ref, prefix, lr in curves:
        q2.setdefault(kind, [])
        levels = sorted({float(p["group"].split("_p")[1]) for p in pts if p["group"].startswith(f"{prefix}_p") and p["config"] == lr})
        for p in [0.0] + levels:
            ss = seeds_of(ref) if p == 0 else seeds_of(f"{prefix}_p{p}/{lr}")
            if not ss:
                continue
            bests = [max(s, key=lambda x: x["gsm8k"]) for s in ss]
            e = dict(p=p, seeds=len(ss))
            for name, vals in [("best_gsm8k", [b["gsm8k"] for b in bests]), ("prior_at_best", [b["prior_avg"] for b in bests]),
                               ("kl_at_best", [b["kl_fwd"] for b in bests]),
                               ("kl_general_at_best", [b.get("kl_fwd_general", NAN) for b in bests]), ("prior_at_fixed", [at_acc(s, base, fixed) for s in ss])]:
                e[name], e[name + "_sd"], _ = mean_sd(vals)
            q2[kind].append(e)
    summary["q2_noise"] = q2
    panels = [("best_gsm8k", "best GSM8K"), ("prior_at_best", "prior score at best checkpoint"),
              ("kl_at_best", "KL(π0||π), GSM8K prompts, at best"), ("kl_general_at_best", "KL(π0||π), general prompts, at best")]
    kinds = [k for k in q2 if k != "fixed_accuracy"]
    if all(any(not math.isnan(e["prior_at_fixed"]) for e in q2[k]) for k in kinds):
        panels.append(("prior_at_fixed", f"prior score at GSM8K={fixed:.3f}"))
    fig, ax = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8))
    for i, kind in enumerate(kinds):
        es, color = q2[kind], f"C{i}"
        for k, (key, _) in enumerate(panels):
            xs = [e["p"] for e in es if not math.isnan(e[key])]; ys = [e[key] for e in es if not math.isnan(e[key])]
            if xs:
                ax[k].plot(xs, ys, "o-", color=color, label="GRPO" if kind == "grpo" else f"SFT {(kind[4:] or qlr)}")
    ax[1].axhline(base["prior_avg"], color="k", ls=":", lw=1, label="base")
    for k, (_, t) in enumerate(panels):
        ax[k].set_xlabel("noise rate p"); ax[k].set_title(t, fontsize=9); ax[k].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{a.out}/noise.png", dpi=150); plt.close()

    # 5) Q3 mixing: forgetting at an accuracy every mix run and GRPO reach
    # the mixing runs use their own LR (run_fast.sh: the LR at which the SFT reference data forgot most); m=0 is the
    # SFT reference data at that LR
    mcfgs = sorted({p["config"] for p in pts if p["group"].startswith("mix_ext_m")})
    mlr = mcfgs[0] if mcfgs else qlr
    ms = sorted({float(g.split("_m")[-1]) for g in groups if g.startswith("mix_ext_m")})
    mix_runs = [(0.0, seeds_of(f"{sft_group}/{mlr}"))] + [(m, seeds_of(f"mix_ext_m{m}/{mlr}")) for m in ms]
    mix_runs = [(m, ss) for m, ss in mix_runs if ss]
    grpo_ss = seeds_of(a.grpo_ref)
    q3 = {"points": [], "mix_lr": mlr}
    if mix_runs and grpo_ss:
        reach = [max(p["gsm8k"] for s in ss for p in s) for _, ss in mix_runs] + [max(p["gsm8k"] for s in grpo_ss for p in s)]
        t3 = min(reach)
        q3["matched_accuracy"] = t3
        q3["matched_valid"] = bool(t3 > base["gsm8k"])
        gd, gsd, gn = mean_sd([base["prior_avg"] - at_acc(s, base, t3) for s in grpo_ss])
        q3["grpo_drop"], q3["grpo_drop_sd"] = gd, gsd
        # second criterion, valid even when no SFT run gains accuracy: forgetting of the final model vs GRPO's final
        gfd, _, _ = mean_sd([base["prior_avg"] - max(s, key=lambda p: p["step"])["prior_avg"] for s in grpo_ss])
        q3["grpo_final_drop"] = gfd
        answer = answer_final = None
        for m, ss in mix_runs:
            fin = [max(s, key=lambda p: p["step"]) for s in ss]
            d, dsd, n = mean_sd([base["prior_avg"] - at_acc(s, base, t3) for s in ss])
            fa, _, _ = mean_sd([f["gsm8k"] for f in fin]); fdrop, _, _ = mean_sd([base["prior_avg"] - f["prior_avg"] for f in fin])
            q3["points"].append(dict(m=m, seeds=n, drop_at_matched=d, drop_at_matched_sd=dsd, final_gsm8k=fa, final_drop=fdrop))
            if answer is None and not math.isnan(d) and not math.isnan(gd) and d <= gd:
                answer = m
            if answer_final is None and fdrop <= gfd:
                answer_final = m
        q3["answer_smallest_m"] = answer if q3["matched_valid"] else None
        q3["answer_smallest_m_final"] = answer_final
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        P = q3["points"]
        if q3["matched_valid"]:
            ax[0].plot([e["m"] for e in P], [e["drop_at_matched"] for e in P], "o-", label=f"SFT + general data, at GSM8K={t3:.3f}")
        go = seeds_of(f"sft_general_only/{mlr}")
        if go:
            fin = [max(s, key=lambda p: p["step"]) for s in go]
            q3["general_only_final_drop"] = mean_sd([base["prior_avg"] - f["prior_avg"] for f in fin])[0]
            q3["general_only_final_gsm8k"] = mean_sd([f["gsm8k"] for f in fin])[0]
            ax[0].plot([1.0], [q3["general_only_final_drop"]], "D", color="C2", label="general data only (control), final model")
            ax[1].plot([1.0], [q3["general_only_final_gsm8k"]], "D", color="C2", label="general data only (control)")
        ax[0].plot([e["m"] for e in P], [e["final_drop"] for e in P], "s--", color="C1", label="SFT + external general data (alpaca), final model")
        # same general prompts, answered by the base model itself (PLAN H3 "self replay")
        q3["self_points"] = []
        for m in sorted({float(g.split("_m")[-1]) for g in groups if g.startswith("mix_self_m")}):
            ss = seeds_of(f"mix_self_m{m}/{mlr}")
            if ss:
                fin = [max(s, key=lambda p: p["step"]) for s in ss]
                q3["self_points"].append(dict(m=m, seeds=len(ss), final_drop=mean_sd([base["prior_avg"] - f["prior_avg"] for f in fin])[0],
                                              final_gsm8k=mean_sd([f["gsm8k"] for f in fin])[0]))
        SP = q3["self_points"]
        if SP:
            ax[0].plot([e["m"] for e in SP], [e["final_drop"] for e in SP], "v-", color="C4", label="SFT + self-generated general data, final model")
            ax[1].plot([e["m"] for e in SP], [e["final_gsm8k"] for e in SP], "v-", color="C4", label="final GSM8K, self-generated general data")
        if q3["matched_valid"] and not math.isnan(gd):
            ax[0].axhline(gd, color="C3", ls="--", label="GRPO at matched GSM8K")
        ax[0].axhline(gfd, color="C3", ls=":", label="GRPO final model")
        ax[0].set_title(f"forgetting vs general-data fraction (SFT {mlr}, {sft_group} data)", fontsize=9)
        ax[1].plot([e["m"] for e in P], [e["final_gsm8k"] for e in P], "o-", label="final GSM8K, external general data")
        ax[1].axhline(base["gsm8k"], color="k", ls=":", label="base")
        for x in ax:
            x.set_xlabel("fraction of general data in the SFT mix"); x.legend(fontsize=7)
        ax[0].set_ylabel("drop in avg prior score"); ax[1].set_ylabel("GSM8K")
        plt.tight_layout(); plt.savefig(f"{a.out}/mixing.png", dpi=150); plt.close()
    summary["q3_mixing"] = q3

    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(f"base GSM8K {base['gsm8k']:.3f}, prior {base['prior_avg']:.3f}; SFT ref {a.sft_ref}; GRPO ref {a.grpo_ref}")
    print(f"matched target {tgt:.3f}")
    for col, f in kl_fit.items():
        print(f"forgetting~{col}: quadratic R² = {fmt(f['r2_quadratic'])}, Spearman ρ = {fmt(f['spearman'])} over {f['n_points']} points")
    print(f"{'config':32s} {'seeds':>5s} {'bestGSM':>12s} {'prior@best':>12s} {'KL@best':>10s} {'prior@target':>13s}")
    for r in rows:
        print(f"{r['config']:32s} {r['seeds']:5d} {fmt(r['best_gsm8k'], r['best_gsm8k_sd'], r['seeds']):>12s} "
              f"{fmt(r['prior_at_best'], r['prior_at_best_sd'], r['seeds']):>12s} {fmt(r['kl_at_best']):>10s} "
              f"{fmt(r['prior_at_target'], r['prior_at_target_sd'], r['seeds']):>13s}")
    for e in q1:
        print(f"Q1 {e['config']}: closes {100 * e['gap_closed']:.0f}% of the SFT->GRPO forgetting gap at {tgt:.3f}")
    for kind in kinds:
        for e in q2[kind]:
            print(f"Q2 {kind:4s} p={e['p']:.1f}: best {fmt(e['best_gsm8k'])} prior@best {fmt(e['prior_at_best'])} "
                  f"KL@best {fmt(e['kl_at_best'])} prior@{fixed:.3f} {fmt(e['prior_at_fixed'])}")
    if q3.get("points"):
        for e in q3.get("self_points", []):
            print(f"Q3 self-generated general data m={e['m']:.2f}: final drop {fmt(e['final_drop'])} final GSM8K {fmt(e['final_gsm8k'])}")
        if "general_only_final_drop" in q3:
            print(f"Q3 control: general data only at {q3['mix_lr']}: final drop {fmt(q3['general_only_final_drop'])}, "
                  f"final GSM8K {fmt(q3['general_only_final_gsm8k'])}")
        print(f"Q3 matched accuracy {q3['matched_accuracy']:.3f} (valid: {q3['matched_valid']}); GRPO drop {fmt(q3['grpo_drop'])}")
        for e in q3["points"]:
            dm = fmt(e['drop_at_matched'], e['drop_at_matched_sd'], e['seeds']) if q3['matched_valid'] else "n/a (invalid)"
            print(f"Q3 m={e['m']:.2f}: drop@matched {dm} "
                  f"final drop {fmt(e['final_drop'])} final GSM8K {fmt(e['final_gsm8k'])}")
        print(f"Q3 (SFT {q3['mix_lr']}) smallest m with forgetting <= GRPO: at matched accuracy {q3['answer_smallest_m']}; "
              f"final models {q3['answer_smallest_m_final']} (GRPO final drop {fmt(q3['grpo_final_drop'])})")


if __name__ == "__main__":
    main()
