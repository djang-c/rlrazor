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

## F. The overnight fast protocol (`llm/run_fast.sh`, results in `runs_fast/`, 2026-12-07/08)

The lite profile was projected (from measured rates) to need several days on this RTX 5090 Laptop (24 GB, 95 W).
The task had to finish by 2026-12-08 10:45, so `run_fast.sh` runs a reduced matrix. Core runs go first; extras are
admitted only when their **empirical** estimate (`llm/fast_eta.py`: s/step and s/eval measured on this machine,
×1.15 safety) ends before 09:30. Everything below is a deliberate cut or change and limits the conclusions.

**Eval protocol (fast).** 200 items per benchmark (hellaswag, winogrande, arc_challenge, truthfulqa_mc2, ifeval),
MMLU 10 items × 57 subjects = 570. HumanEval dropped. GSM8K: the full 1,319-item test set. KL: 300 GSM8K test
prompts (`kl_fwd`) and 200 held-out general prompts (`kl_fwd_general`), base samples at T=1, exact per-token KL in fp32.
`runs_fast/base` is re-evaluated under this protocol, so nothing is mixed with `runs/`. With 200 items, one
benchmark's SE is about 3.5 points, and prior_avg's SE is about 1 point. `llm/bootstrap_ci.py` gives paired 95% CIs
(`results/fast_ci.csv`); item order was verified identical across models (89–98% per-item agreement vs ~50% by chance).

**Training.** SFT: 2 epochs, effective batch 32, constant LR with 20 warmup steps, LRs {1e-5, 5e-5} (no 1e-6/3e-6
points). GRPO (Dr. GRPO, beta=0, 32 prompts × 8 generations, T=1, 512 tokens): **one** LR (2e-6, chosen from the
phase-1 pilot) and 150 steps (4,800 prompts, ~0.64 epoch). Noise-GRPO runs: 100 steps. Seeds: 1 per config unless
an extra seed run fits before the deadline.

**SFT data: teacher instead of gold for Q2/Q3.** SFT on the human GSM8K solutions (`sft_gold`) makes this model
*worse* at GSM8K (0.491 → 0.336 at lr 1e-5, 0.234 at lr 5e-5). The answers are terse, and the model loses its
step-by-step format and makes real reasoning errors (checked per item). So gold SFT never reaches GRPO's accuracy,
and no matched-accuracy comparison is possible. The paper's SFT arm used DeepSeek-R1 answers filtered for
correctness. Here `sft_teacher` uses Qwen2.5-3B-Instruct (k=4 samples at T=0.7, keep 1 correct; 7,234 of 7,473
prompts). The SFT data used by Q2/Q3/seeds was chosen by rule: the (data, LR) with the best GSM8K at any checkpoint
over teacher and gold. That is teacher at lr 1e-5 (peak 0.506), logged in `logs/run_fast.log`.

**LR confound and Q3's LR.** At lr 5e-5, SFT forgets whatever the data (teacher, gold, self). Training loss on the
model's *own* samples rises from 0.23 to 0.33 in the first 30 steps, so this LR is simply destructive for a 0.5B
model. At lr 1e-5, no SFT data forgets measurably, but no SFT data gains GSM8K accuracy either. Hence (a) self-SFT
(Q1) runs at **both** LRs and is compared LR for LR, and (b) the mixing runs (Q3) use the LR at which teacher SFT
forgot (5e-5, `MLR` in `run_fast.sh`): mixing can only remove forgetting that exists. Because SFT never reaches
GRPO's accuracy, Q3 is also answered with a final-model criterion (`answer_smallest_m_final`: smallest m whose
final prior drop is ≤ GRPO's final drop), next to the PLAN's matched-accuracy criterion.

**Noise (Q2).** p ∈ {0.2, 0.4} core, {0.1, 0.3} as extras. SFT label noise is applied to the teacher data
(`llm/make_noise.py`: the last `\boxed{}` is replaced by a near-miss wrong answer; realized fractions 0.098, 0.195,
0.290, 0.396; verified that no corrupted row still grades correct and that clean rows are unchanged). GRPO reward
noise flips each reward with probability p. The two are analogous, not identical.

**Extras reordered after core (04:35).** Mixing at m = 0.1/0.3/0.6 removed none of the forgetting at lr 5e-5
(final drop 2.8–3.4 pt vs 3.4 pt at m = 0), so the planned finer mixing points (0.45/0.2/0.05) could not change
Q3's answer and were dropped. Added: (a) `sft_general_only/lr5e-5`, SFT on the general data alone for the same
454 steps (does this LR forget whatever the data?); (b) noisy-label SFT at lr 5e-5 (p = 0.4, then 0.2), because
the core noise runs used lr 1e-5, where even clean SFT does not forget. The new order: rft_online, GRPO seed 1,
noise SFT p0.4 @5e-5, general-only, teacher seed 1, noise SFT p0.2 @5e-5, then the 1e-5 noise points, the
keep1 seed and the GRPO p0.1/p0.3 runs, each run only if it fits. To load the new order, the scheduler process
alone was stopped (rft_online training kept running), and the supervisor restarted it once training ended. That
run's wall time is missing from `logs/timing.tsv`, which affects only the ETA rates.

**Second reorder (07:15).** Two more Q3 runs were inserted before teacher seed 1: (c) the general-only control's
step count was capped at the teacher run's 454 steps (`--max_steps`, so it matches m = 0 exactly), and
(d) `mix_self_m0.3/lr5e-5`, the m = 0.3 mix with the base model's own answers to the general prompts
(`data/general_self.jsonl`, PLAN H3's self replay) instead of alpaca's. As before, only the scheduler process was
stopped while `noise_sft_p0.4/lr5e-5` kept training. The supervisor restarted the scheduler at 07:27, and the run
was evaluated normally.

**What ran in the end.** After the second reorder: general-only (07:50), mix_self m = 0.3 (08:16), teacher
seed 1 at lr 1e-5 (08:46), noise SFT p 0.2 at lr 5e-5 (09:06), and mix_self m = 0.1 (09:27). The deadline gate
skipped noise SFT p 0.1/0.3 at lr 1e-5, the keep1 lr 5e-5 seed and GRPO reward noise p 0.1/0.3. "ALL DONE" was
logged at 09:27, and the supervisor exited cleanly.

**Additional finding recorded here.** The paper's predictor, KL on the new task's prompts, does not predict
forgetting in this sweep (R² 0.08 over 90 checkpoints). KL on 200 held-out general prompts does (R² 0.85). For
that reason `kl_fwd_general` is reported next to `kl_fwd` everywhere.

**Not run (time).** `sft_self_keep1_ep4`, `sft_gold_matched`, `rft_iterative`, `mix_self` at m = 0.6, mixing at m = 0.45/0.65,
E5 extensions, and a reverse-KL / L2 predictor table beyond what `analyze.py` prints.

**Incidents.** (1) 20:25: the scheduler's data-choice step printed a Python tuple, so QDATA became
`data/('sft_teacher',.jsonl`. It was caught from the log before any run used it. Only the scheduler process was
stopped; the running GRPO job kept going, and a fixed scheduler resumed after it. No result was affected.
The fixed scheduler was started by a waiter shell that did not carry the tuned memory settings
(`SFT_MICRO=8 GRPO_MICRO=8 GRPO_VLLM_MEM=0.30 VLLM_SLEEP=0`). So every run started between 20:25 and 05:41
(self-SFT, noise, mixing, rft_online) used `hw_profile.sh`'s conservative defaults for this card (SFT micro-batch 4
× accumulation 8, GRPO micro-batch 2 × 128, vLLM 0.25 with sleep mode). **Effective batch sizes are identical**
(32 SFT examples, 256 GRPO completions per step; recorded in each `train_args.json`), so the optimization is the
same up to floating-point summation order. Only speed changed: GRPO ~26.7 vs ~24.5 s/step. From 05:41 on, runs use
the tuned settings again.
(2) `llm/supervise_fast.sh` restarts the scheduler (max 3 times) if a crash exits it, and logs every restart in
`logs/run_fast.log`. Its first restart (05:39, after the deliberate stop above) failed harmlessly: no venv, so the
first `python` call failed. It also misread its own log line as "ALL DONE" and exited. Both are fixed, and the
scheduler was restarted by hand at 05:41 with the venv and tuned settings.
