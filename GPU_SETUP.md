# Running PLAN.md on an RTX 5080 / 5090

Linux box with one Blackwell GeForce card (5080 = 16 GB, 5090 = 32 GB), NVIDIA driver ≥ 570.
Everything runs from the repo root. Memory settings are picked automatically from VRAM (`llm/hw_profile.sh`).
What changed relative to the plan, and why, is in `report/DEVIATIONS.md`.

## 1. Setup (PLAN §15.1–3)
```bash
bash setup.sh                       # uv venv (py3.12), vLLM + its CUDA>=12.8 torch, TRL, lm-eval; writes requirements.lock
source .venv/bin/activate
python llm/check_env.py             # must print OK: sm_120 kernels, TRL fields used by this code
python -m pytest tests -q           # extraction tests, 7,473-row gold round-trip, 1-0 REINFORCE advantages
bash llm/smoke_test/smoke.sh        # CPU pipeline smoke test, ~3 min
bash llm/smoke_test/gpu_smoke.sh    # REAL model, tiny budgets: vLLM colocate GRPO + lm-eval on this card
```
If `gpu_smoke.sh` OOMs, lower the knob for the failing stage and re-run, e.g. `GRPO_MICRO=1 GRPO_VLLM_MEM=0.2`
or `EVAL_GPU_MEM=0.4`. Record any override in `report/DEVIATIONS.md` and keep it for every run.

## 2. Gates before any sweep (PLAN §15.4–9)
```bash
STAGES="data base klcheck pilot" bash llm/run_all.sh
```
- `data`: GSM8K, self-data (k=16 → keep1/keep4), matched subset, alpaca 20k + 300 held-out prompts, base answers
  to 14k general prompts, contamination check → `data/STATS.md`.
- `base`: evaluates the base model and runs `check_base.py`: GSM8K 25–60%, boxed-format rate, truncation <5%, every
  benchmark above chance. **Exits non-zero = stop and ask** (PLAN §0.4). Inspect
  `runs/base/metrics_gsm8k_outputs.jsonl` by hand.
- `klcheck`: KL(base‖base)=0 and KL > 0 after one SFT step.
- `pilot`: 40 GRPO steps at 2e-6 with `check_pilot.py` (reward +3 pts, sane length, no NaN). If it fails, retry with
  `PILOT_LRS=5e-6`, then stop and ask. **Then re-estimate the budget** from `logs/timing.tsv` into DEVIATIONS.md §E.

## 3. Experiments (PLAN §15.11–17)
```bash
STAGES="main aggregate analyze" bash llm/run_all.sh                    # E1 + core E2; check H0 qualitatively
BEST_SFT_LR=<from E1> BEST_GRPO_LR=<from E1> \
  STAGES="q1 noise mix seeds aggregate analyze" bash llm/run_all.sh    # rest of E2, E3, E4, extra seeds
PROFILE=full ...                                                       # only after lite is reported end to end
```
Every stage is idempotent: re-run the same command after a crash. Logs go to `logs/{train,eval,data}/*.log` and wall
times to `logs/timing.tsv`. Results go to `runs/<group>/<run>/[checkpoint-N/]metrics.json` → `results/all_metrics.csv`
→ `report/figs/`.

Useful knobs: `BENCH_EVERY=2` (benchmarks on every other checkpoint), `SEEDS="1 2"`, `MIX_SEED_M=0.35`,
`TEACHER=1`, `ITERATIVE=1`, `FORCE=1` (skip the gates: don't), and `CUDA_VISIBLE_DEVICES=1` for a second card
(run independent stages per GPU; no data parallelism needed).

Disk (`llm/guards.sh`, on by default): fp32 checkpoints are ~2 GB each.
- **Cleanup:** after each run is fully evaluated, its rows are written to `results/all_metrics.csv` and its
  `checkpoint-N` weights are deleted. Metrics, configs and per-item eval files stay. Final run dirs keep their
  weights (~2 GB per run, ~60 GB for lite). Nothing is deleted if `aggregate.py` fails (e.g. mixed eval protocols).
  `AUTO_PRUNE=0` turns it off. `STAGES=cleanup` runs it by hand.
- **Disk guard:** before each training/data job, at least `MIN_FREE_GB=40` must be free on the drive holding
  `runs/`. If not, it cleans up first, then pauses and re-checks every 5 min (`DISK_WAIT=0`: exit instead).
  Log: `logs/guards.log`.
- To keep everything on another drive: `ln -s /mnt/big/rlrazor_runs runs` before the first run.
- The KL 300-vs-600 check needs a mid-training checkpoint: run it with `AUTO_PRUNE=0`, or point `KLCHECK_CKPT` at
  a final run dir.

## 4. Still to do (analysis code; does not block training)
`llm/analyze.py` still lacks the bootstrap CIs and the matched-accuracy table at several targets (PLAN §11.3), and
the figure set is not yet the exact §11.2 list. The per-item eval files it will need are already written for every
checkpoint, so no re-evaluation is needed.
