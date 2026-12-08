"""Empirical runtime estimate (minutes) for one run_fast.sh job, from what has already run on this machine.

  python llm/fast_eta.py sft  <data.jsonl> <mix> <epochs> <save_every> [max_steps]   # training + eval of every checkpoint
  python llm/fast_eta.py grpo <max_steps> <save_every>
  python llm/fast_eta.py rates                                           # print the measured rates and their basis

Rates come from logs/timing.tsv (wall time per logged job) joined with train_args.json (steps actually trained):
  SFT s/step and GRPO s/step = sum(train wall time) / sum(steps) over finished runs (startup overhead amortized in);
  eval s/checkpoint = mean wall time of finished run_fast evaluations.
Before the first measurement of a kind, fall back to this machine's GPU smoke test (2026-12-07): SFT 1.55 s/step,
GRPO 22 s/step (+2 min vLLM startup), eval 5 min/checkpoint. The GRPO rate also uses the 40-step phase-1 pilot.
"""
import glob, json, math, os, sys

RUNS = os.environ.get("RUNS", "runs_fast")
SAFETY = 1.15
PRIOR = {"sft": 1.55, "grpo": 22.0, "eval": 300.0}
BS = 32


def timings():
    t = {}
    if os.path.exists("logs/timing.tsv"):
        for line in open("logs/timing.tsv"):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 3 and f[2].isdigit():
                t[f[1]] = int(f[2])  # last entry wins (re-runs)
    return t


def rates():
    t = timings()
    acc = {"sft": [0, 0], "grpo": [0, 0]}
    for ta_path in glob.glob(f"{RUNS}/*/*/train_args.json"):
        ta = json.load(open(ta_path))
        run = os.path.dirname(ta_path)
        name = "fast/train/" + os.path.relpath(run, RUNS).replace("/", "_")
        m, steps = ta.get("method"), ta.get("total_steps")
        if m in acc and steps and name in t:
            acc[m][0] += t[name]; acc[m][1] += steps
    pilot = glob.glob("runs/_pilot/*/train_args.json")
    for p in pilot:
        ta = json.load(open(p)); name = "train/pilot_" + os.path.basename(os.path.dirname(p))
        if ta.get("total_steps") and name in t:
            acc["grpo"][0] += t[name]; acc["grpo"][1] += ta["total_steps"]
    out = {}
    for k, (sec, steps) in acc.items():
        out[k] = (sec / steps, f"{steps} measured steps") if steps else (PRIOR[k], "smoke-test prior")
    ev = [v for k, v in t.items() if k.startswith("fast/eval/")]
    out["eval"] = (sum(ev) / len(ev), f"{len(ev)} measured evals") if ev else (PRIOR["eval"], "prior")
    return out


def n_rows(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 7473


def main():
    r = rates()
    kind = sys.argv[1]
    if kind == "rates":
        for k, (v, basis) in r.items():
            print(f"{k:5s} {v:7.2f} s/{'checkpoint' if k == 'eval' else 'step'}  ({basis})")
        return
    if kind == "sft":
        data, mix, epochs, save = sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
        rows = n_rows(data); rows += round(rows * mix / (1 - mix)) if mix > 0 else 0
        steps = math.ceil(rows * epochs / BS)
        if len(sys.argv) > 6:
            steps = min(steps, int(sys.argv[6]))
        train = steps * r["sft"][0]
    else:
        steps, save = int(sys.argv[2]), int(sys.argv[3])
        train = steps * r["grpo"][0] + (120 if r["grpo"][1].endswith("prior") else 0)
    ckpts = steps // save + (0 if steps % save == 0 else 1)  # final == last checkpoint when divisible (metrics copied)
    total = (train + ckpts * r["eval"][0]) * SAFETY
    print(max(1, math.ceil(total / 60)))


if __name__ == "__main__":
    main()
