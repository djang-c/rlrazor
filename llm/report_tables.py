"""Markdown tables for report/REPORT.md, generated from results/fast_metrics.csv + results/fast_ci.csv (no hand-typed numbers).

  python llm/report_tables.py --metrics results/fast_metrics.csv --ci results/fast_ci.csv --out report/tables_fast.md
"""
import argparse, csv, os

BENCH = ["hellaswag", "winogrande", "arc_challenge", "truthfulqa_mc2", "mmlu", "ifeval"]
ORDER = ["grpo", "rft_online", "sft_teacher", "sft_gold", "sft_self_keep1", "sft_self_keep4", "noise_grpo", "noise_sft",
         "mix_ext", "sft_general_only"]


def sort_key(path):
    g, cfg = path.split("/")[1], path.split("/")[2]
    i = next((k for k, o in enumerate(ORDER) if g.startswith(o)), len(ORDER))
    return (i, g, cfg)


def pt(x):
    return f"{100 * float(x):+.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/fast_metrics.csv")
    ap.add_argument("--ci", default="results/fast_ci.csv")
    ap.add_argument("--out", default="report/tables_fast.md")
    a = ap.parse_args()
    M = {r["path"]: r for r in csv.DictReader(open(a.metrics))}
    C = {r["path"]: r for r in csv.DictReader(open(a.ci))}
    base = next(r for r in M.values() if r["group"] == "base")
    finals = sorted([p for p in C if "checkpoint-" not in p and p in M], key=sort_key)
    L = []
    L.append(f"Base model (Qwen2.5-0.5B-Instruct): GSM8K {float(base['gsm8k']):.3f}, prior_avg {float(base['prior_avg']):.3f}.\n")
    L.append("### Final models: change vs base (percentage points; paired-bootstrap 95% CI over items)\n")
    L.append("| run | steps | GSM8K | ΔGSM8K [95% CI] | Δprior_avg [95% CI] | KL (GSM8K prompts) | KL (general prompts) |")
    L.append("|---|---:|---:|---|---|---:|---:|")
    for p in finals:
        m, c = M[p], C[p]
        L.append(f"| {p[len('runs_fast/'):]} | {m['train_steps']} | {float(m['gsm8k']):.3f} | "
                 f"{pt(c['d_gsm8k'])} [{pt(c['d_gsm8k_lo'])}, {pt(c['d_gsm8k_hi'])}] | "
                 f"{pt(c['d_prior'])} [{pt(c['d_prior_lo'])}, {pt(c['d_prior_hi'])}] | "
                 f"{float(m['kl_fwd']):.1f} | {float(m['kl_fwd_general']):.1f} |")
    L.append("\n### Best-GSM8K checkpoint of each run (same columns)\n")
    L.append("| run | step | GSM8K | ΔGSM8K [95% CI] | Δprior_avg [95% CI] | KL (GSM8K prompts) | KL (general prompts) |")
    L.append("|---|---:|---:|---|---|---:|---:|")
    for p in finals:
        cks = [q for q in C if q.startswith(p + "/checkpoint-")] or [p]
        b = max(cks, key=lambda q: float(C[q]["gsm8k"]))
        m, c = M.get(b, M[p]), C[b]
        L.append(f"| {p[len('runs_fast/'):]} | {m['checkpoint_step']} | {float(m['gsm8k']):.3f} | "
                 f"{pt(c['d_gsm8k'])} [{pt(c['d_gsm8k_lo'])}, {pt(c['d_gsm8k_hi'])}] | "
                 f"{pt(c['d_prior'])} [{pt(c['d_prior_lo'])}, {pt(c['d_prior_hi'])}] | "
                 f"{float(m['kl_fwd']):.1f} | {float(m['kl_fwd_general']):.1f} |")
    L.append("\n### Per-benchmark change of the final models vs base (points; 200 items each, MMLU 570)\n")
    L.append("| run | " + " | ".join(BENCH) + " |")
    L.append("|---|" + "---:|" * len(BENCH))
    L.append("| *base (absolute)* | " + " | ".join(f"{float(base[b]):.3f}" for b in BENCH) + " |")
    for p in finals:
        m = M[p]
        L.append(f"| {p[len('runs_fast/'):]} | " + " | ".join(pt(float(m[b]) - float(base[b])) for b in BENCH) + " |")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print(f"wrote {a.out}: {len(finals)} final models")


if __name__ == "__main__":
    main()
