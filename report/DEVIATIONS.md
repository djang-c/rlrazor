# DEVIATIONS.md — departures from PLAN.md and fixes to the starter code

Started 2026-12-07 when the code was set up for consumer Blackwell GPUs. Append to this file whenever anything
else changes (PLAN §0.3).

## A. Hardware: RTX 5080 (16 GB) / RTX 5090 (32 GB) instead of an 80 GB A100/H100

PLAN §4.1 assumes ≥40 GB. A 0.5B full fine-tune with fp32 master weights needs about 8 GB for weights, gradients and
Adam state. That fits both cards. Only **memory knobs** change, and `llm/hw_profile.sh` picks them from VRAM:

| setting | 80 GB (plan) | 5090 / 32 GB | 5080 / 16 GB |
|---|---|---|---|
| SFT micro-batch (effective batch 32 kept by grad-accum) | 8 | 8 | 4 |
| GRPO micro-batch, completions/forward (effective 256/step kept) | 16 | 8 | 2 |
| vLLM colocate `vllm_gpu_memory_utilization` (fraction of total VRAM) | 0.30 | 0.30 | 0.25 |
| vLLM sleep mode during optimizer phase | off | off | **on** |
| eval vLLM `gpu_memory_utilization` | 0.6 | 0.5 | 0.5 |

Effective batch sizes, LRs, steps, schedules, seeds and the eval protocol are **identical across GPU classes**, so
results stay comparable. Micro-batching changes only floating-point summation order. The 5080 settings are
conservative and untested: if the pilot shows headroom, raise `GRPO_MICRO`.
Software: Blackwell sm_120 needs CUDA ≥ 12.8 torch builds and driver ≥ 570. `setup.sh` installs vLLM's pinned torch
through `uv --torch-backend=auto`, and `llm/check_env.py` asserts that sm_120 kernels are present.

## B. Fixes to the starter code (these would have invalidated results)

1. **fp32 master weights.** The starter trainers loaded the model in bf16 and set `bf16=True`. That makes the
   weights pure bf16, which PLAN §0.3 / §13.1 forbid (the bf16 "sparse update" artifact). Both trainers now load in
   fp32 and train with bf16 autocast. Consequence: checkpoints are saved in fp32 (~2 GB each instead of ~1 GB).
   `llm/guards.sh` deletes `checkpoint-N` weights automatically once their rows are in
   `results/all_metrics.csv` (finals kept), and pauses jobs when free disk < `MIN_FREE_GB`.
2. **Dr. GRPO for every GRPO run.** The starter code set `scale_rewards` only for `--one_zero`. Plain GRPO and the
   noise runs therefore used TRL's default `"group"` (std-normalized; verified on TRL 1.19). All GRPO runs now use
   `loss_type="dr_grpo"`, `scale_rewards="none"`, `beta=0` (PLAN §8.2: choose once).
3. **Eval isolation.** Each eval stage (GSM8K vLLM / KL base sampling / KL HF / lm-eval vLLM) now runs in its own
   subprocess (PLAN §13.13). In-process vLLM teardown does not reliably free VRAM, and a second instance would OOM
   on 16 GB. Each stage writes a partial json, so an interrupted eval resumes.

## C. Eval protocol choices made before any GPU run (frozen; PLAN §9)

- Loglikelihood tasks (hellaswag, winogrande, arc_challenge, truthfulqa_mc2, mmlu) run **without** the chat
  template. Generation tasks (ifeval, humaneval) run **with** it. All run in one loaded model, one
  `simple_evaluate` call per (chat, limit) group.
- Metrics are fixed per task (acc_norm / acc / prompt_level_strict_acc / pass@1, see `METRIC` in `evaluate.py`).
- Lite: `bench_limit=500` per task and `mmlu_limit=40` per MMLU subtask (57 × 40 ≈ 2.3k). Full: no limits.
- **KL is computed in fp32** (both models), not bf16. This removes a bf16 noise floor from small KLs. Base samples:
  300 GSM8K test prompts, temperature 1, 512 tokens, cached in `cache/`.
- Extra predictors (PLAN §9.3) recorded for every checkpoint: `l2_to_base` (fp32 weight distance) and KL on 200
  **held-out** alpaca prompts (`data/general_heldout_prompts.jsonl`, never used in training or mixing).
- New per-checkpoint fields: `gsm8k_strict` (boxed only, for §13.3), `format_rate`, `mean_len` (tokens),
  `trunc_rate`, KL standard errors. Per-item files (`metrics_gsm8k_outputs.jsonl`, `metrics_bench_items.json`) are
  saved so bootstrap CIs (§11.3) need no re-evaluation.
- Every `metrics.json` stores its `protocol`. `aggregate.py` refuses to build the CSV if protocols differ.

## D. Other

- GRPO: 8 generations × 32 prompts instead of the paper's 64 × 8 (planned trade-off, PLAN §8.2).
- `sft_teacher` (optional) uses `Qwen2.5-3B-Instruct` on a 16 GB card, because 7B bf16 does not fit. It stays
  `Qwen2.5-7B-Instruct` on 32 GB+.
- `rft_iterative` (optional): each round restarts the step counter, so `train_examples_seen` is per round.
- Self-data: one sampling pass of k=16 serves both keep1 and keep4. The starter code sampled twice.
- Added data bookkeeping: `make_data.py` now writes `data/stats.json` and
  `data/STATS.md` and runs the contamination check (`make_data.py check`).
- Verified on this Mac with CPU torch 2.15 / transformers 5.27 / TRL 1.19: unit tests (including the 7,473-row
  gold round-trip and the 1-0 REINFORCE advantage check) and the CPU smoke test pass. **Nothing has run on a GPU or
  with vLLM / lm-eval yet.** `gpu_smoke.sh` is the first such test.

## E. Budget (PLAN §14): unverified projection, replace after the pilot

These are rough guesses and must be replaced with the pilot's numbers. For this workload (0.5B model, vLLM
generation-bound GRPO) a 5090 is assumed to need about 1.3–2× H100 wall time, and a 5080 about 2–3×.

| | H100 (plan) | 5090 (guess) | 5080 (guess) |
|---|---|---|---|
| lite profile | 35–50 h | ~50–100 h | ~80–150 h |
| full profile | 90–140 h | ~120–280 h | not recommended |

Every training and eval job appends its wall time to `logs/timing.tsv`. After `STAGES=pilot`, scale the pilot GRPO
time by 150/40 per lite GRPO run, add the measured eval times, and **replace this table**. If the projection
exceeds the plan by >50%, stop and ask (PLAN §0.4). Cost cuts: `BENCH_EVERY=2` (benchmarks on every other
checkpoint plus finals), and keep the optional groups off (lite default).
