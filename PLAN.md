# PLAN.md — Small-scale reproduction of "RL's Razor" + three follow-up questions

**Target executor:** Claude Code, running on a Linux box with ≥1 NVIDIA GPU (80 GB A100/H100 strongly preferred).
**Model:** `Qwen/Qwen2.5-0.5B-Instruct`. **New task:** GSM8K. **Methods:** SFT vs GRPO (+ variants).
**Paper:** Shenfeld, Pari, Agrawal, *RL's Razor: Why Online Reinforcement Learning Forgets Less*, arXiv:2509.04259 (ICLR 2026).

Read this whole document before writing any code. Sections 0–3 explain *why*; sections 4–14 explain *exactly what to do*; section 15 is the ordered task checklist; the appendices hold reference code and numbers.

---

## 0. Instructions to Claude Code (read first)

1. **Goal.** Produce (a) a learning-vs-forgetting comparison of SFT and GRPO on Qwen2.5-0.5B-Instruct fine-tuned on GSM8K, (b) a test of the paper's "forgetting law" (forgetting ≈ f(KL(π₀‖π) measured on the new task)), and (c) answers to three follow-up questions:
   - **Q1:** Does SFT on the model's *own* correct answers (rejection-sampling fine-tuning, "self-SFT") forget like SFT or like RL?
   - **Q2:** Which method holds up better under noise — SFT with noisy labels or GRPO with noisy rewards?
   - **Q3:** How much general data must be mixed into SFT before it forgets as little as GRPO?
2. **Deliverables** (all under `results/` and `report/`):
   - `report/REPORT.md`: answers to Q1–Q3 with numbers, figures and confidence intervals, written against the hypotheses in §3.
   - `report/figs/*.png`: the figures listed in §11.
   - `results/all_metrics.csv`: one row per evaluated checkpoint (schema in §11.1).
   - All training configs (`runs/**/train_args.json`) and eval outputs (`runs/**/metrics.json`).
3. **Ground rules.**
   - Never change the evaluation protocol midway. If you must change it, re-evaluate **every** checkpoint, base included.
   - Every number in the report must come from a file in `results/` or `runs/`. No numbers from memory.
   - Log everything (stdout to `logs/<run>.log`). Never delete checkpoints until `results/all_metrics.csv` has their rows.
   - Pin library versions (§4.2) in `requirements.lock`. If an API differs from what this plan assumes, adapt the code and write the change down in `report/DEVIATIONS.md`.
   - Run the **smoke test** (§5.3) before any long job. Run the **sanity checks** (§6) before any sweep.
   - Train in **bf16 with fp32 master weights** (the HF Trainer default with `bf16=True`). Do *not* train with pure-bf16 weights (see §13.1).
   - Prefer finishing the *lite* profile end-to-end (all of §15 through the report) before expanding to the *full* profile.
4. **Stop and ask the human** if: base GSM8K accuracy is outside 25–60% (prompt/extraction bug likely); GRPO reward does not rise within 60 steps at any lr; any benchmark's base score is near chance; or compute needs are on track to exceed the budget in §14 by >50%.

---

## 1. Background: what the paper claims (summary)

### 1.1 Headline claims
- **Empirical:** At *matched* new-task performance, RL fine-tuning (GRPO, binary success reward, **no KL penalty**) preserves prior capabilities far better than SFT. They show this for Qwen2.5-3B-Instruct on math (Open-Reasoner-Zero), science QA (SciKnowEval Chem L-3) and tool use (ToolAlpaca), and for OpenVLA-7B on a robotic pick-and-place task.
- **Forgetting law:** The amount of forgetting is predicted by the forward KL between base and fine-tuned policy, measured **on the new task's inputs**: `E_{x∼τ}[ KL(π₀(·|x) ‖ π(·|x)) ]`. This needs no data from the old tasks. Quadratic fit R² = 0.96 on the toy task (ParityMNIST) and 0.71 on the LLM experiments.
- **RL's Razor:** Many policies solve a new task. On-policy RL is implicitly biased toward the one closest in KL to the base model. SFT converges to whichever distribution its labels define, which can be arbitrarily far away.
- **Mechanism ablation (their Fig. 4, Science QA):** They cross {on-policy, offline} × {with negatives, without}. GRPO (on-policy + negatives) and 1-0 REINFORCE (on-policy, positives only) behave alike and forget little. SFT (offline, positives) and SimPO (offline + negatives) behave alike and forget a lot. Conclusion: **on-policy sampling, not negative gradients, is what matters.**
- **Oracle test:** In ParityMNIST they compute the KL-minimal labelling that is still 100% correct (`q* ∝ π₀ restricted to correct labels`) and run SFT on it. That run forgets *less than RL*, which shows the benefit comes from where the solution sits in distribution space, not from RL itself. An SFT student distilled from an RL teacher matches the teacher's trade-off.
- **Rejected predictors** (ParityMNIST R², quadratic fit): forward KL 0.96; reverse KL 0.93; TV 0.80; Fisher-weighted L2 weight change 0.58; spectral norm 0.58; activation L2 0.55; weight L1 0.34. The "RL updates are sparse" effect turned out to be a **bf16 artifact**: small updates below bf16 resolution get rounded away. With fp32 the updates are dense and full-rank.
- **Scale:** For SFT, the learning-forgetting trade-off on Science QA was the same for Qwen2.5 3B, 7B and 14B.

### 1.2 Theory (simplified, binary reward, finite output space)
- **Lemma (rejection sampling = I-projection):** Sampling from p and keeping only y with R(y)=1 gives `q_RS = p(·|R=1) = argmin_{q: E_q R = 1} KL(q ‖ p)`.
- **Lemma (policy gradient = M-projection):** One policy-gradient step on `E_{y∼π}[R log π]` equals a gradient step on `−E_{y∼q}[log π]` with `q ∝ π·R`. In other words, an SFT step toward the rejection-sampled version of the *current* policy.
- **Theorem:** Alternating these two projections is EM with information projections. If the policy family is an exponential family that can represent an optimal policy, it converges to `argmin_{π ∈ P* ∩ Π} KL(π ‖ π₀)`.
- Caveat they state: neural policy classes are not e-flat, so this is a principled explanation of a bias, not a guarantee.

### 1.3 Their LLM training details (reuse where sensible)
| | SFT | GRPO |
|---|---|---|
| LR sweep | {1,3,5,7,9}e-5 | {1,2,3,4,5}e-5 (for 3B) |
| Scheduler | constant or cosine, 50 warmup | constant, 50 warmup |
| Epochs | {1,2} | 1 |
| Batch | {16,32,64,128} | 8 prompts × 64 generations |
| Other | AdamW, wd 0, grad-norm 1, bf16 | KL coef 0, μ ∈ {1,2}, loss = Dr. GRPO |

SFT targets for math: DeepSeek-R1 responses filtered for a correct final answer (one per prompt, up to 16 tries; 96% coverage).
Pareto protocol: train dozens of hyperparameter configurations, keep models within 2 accuracy points of the frontier, fit an exponential curve.
Forgetting benchmarks: HellaSwag, TruthfulQA, MMLU, IFEval, Winogrande, HumanEval (via lm-evaluation-harness), averaged.

### 1.4 Stated limitations
- No mechanism yet for *why* KL on the new task predicts damage elsewhere.
- Tested only at moderate scale.
- Off-policy online RL algorithms were not studied.

---

## 2. Necessary knowledge (concepts the executor must get right)

### 2.1 The two objectives
- **SFT:** `L = −E_{x∼D, y∼π_β}[log π(y|x)]`. Samples come from a fixed external distribution π_β (human or teacher labels). At the optimum this minimizes `KL(π_β ‖ π)`, which is *mode-covering*: π is pulled to wherever π_β puts mass, however unlikely that was under π₀.
- **Policy gradient / GRPO:** `L = −E_{x∼D, y∼π}[A(x,y) log π(y|x)]`, gradient not taken through the sampler. Samples come from π itself, so updates only reweight outputs π already gives non-negligible probability. GRPO: G samples per prompt, `A = (r − mean_group)` (optionally divided by group std), PPO-style clipped ratio. **Dr. GRPO** (Liu et al. 2025) removes the std division and the per-sequence length normalization.
- **1-0 REINFORCE:** advantage = raw 0/1 reward. Mathematically this is "sample from the current policy, run SFT on the correct samples". It is the *on-policy* version of self-SFT and the bridge between Q1 and GRPO.
- **Self-SFT / RFT / STaR-style:** sample from **π₀ once**, keep correct responses, run SFT on that fixed set. In expectation the target is `π₀(·|correct)`, which is exactly the paper's KL-minimal oracle target. It is *offline*, though: the data does not move as π moves, and multiple epochs on a finite sample can memorize those particular sequences.

### 2.2 Forward vs reverse KL, and which one the law uses
- Paper's predictor: **forward** `KL(π₀ ‖ π)`, expectation over **x from the new task** and **y ∼ π₀**. It blows up where π₀ has mass but π has dropped it. In other words, it measures how much of the base behaviour on these prompts was erased.
- Reverse `KL(π ‖ π₀)` (y ∼ π) is what a GRPO KL penalty constrains. Report it too; the paper found it almost as predictive (0.93 vs 0.96).
- **Estimator for sequences:** draw y ∼ π₀ (temperature 1, the *same* sampling settings as π₀'s natural distribution). Then use `KL ≈ mean_x Σ_t KL( π₀(·|x,y<t) ‖ π(·|x,y<t) )`, the exact per-token KL over the vocabulary summed along the base sample. This is unbiased for the sequence-level forward KL and has much lower variance than the naive `log π₀(y) − log π(y)`. Use ≥300 test prompts, one sample each, with the base samples cached and shared across all checkpoints.

### 2.3 Measuring forgetting
- Forgetting = (base avg benchmark score) − (fine-tuned avg benchmark score). Use the same harness, same settings, same few-shot count and same chat-template choice for every model.
- Always compare methods **at matched new-task accuracy** (Pareto frontier), never at matched steps or epochs. SFT and RL move at very different speeds.

### 2.4 Pareto frontier
- For each method, plot every checkpoint of every hyperparameter run as a point (GSM8K accuracy, avg prior score). The frontier is the set of points not dominated in both coordinates. Compare methods by frontier height at a fixed GSM8K accuracy ("prior score at matched accuracy").

---

## 3. Research questions, hypotheses and what would falsify them

| ID | Question | Prediction (prior) | Falsified if |
|---|---|---|---|
| H0 | Replication: at matched GSM8K accuracy, does GRPO forget less than SFT on gold labels? | Yes. GRPO's frontier is near-flat; SFT's drops. | SFT frontier is within CI of GRPO at the highest matched accuracy both reach. |
| H0b | Does forgetting track forward KL across all methods? | Yes. Quadratic R² ≥ 0.6 (paper's LLM value: 0.71). | R² < 0.4, or methods form clearly separate curves vs KL. |
| H1 | Self-SFT (offline, π₀ samples) forgets like…? | **In between, depending on regime.** 1 epoch with ≥4 samples/prompt → close to RL (low KL). Several epochs with 1 sample/prompt → drifts toward SFT. Chen et al. 2025 found self-SFT forgets more than RL. | If self-SFT ≈ RL in every regime, there is no offline penalty. If self-SFT ≈ gold SFT, the KL story fails for self-generated data. |
| H2 | Noise robustness | GRPO with symmetric reward flips p<0.5 keeps forgetting low (still on-policy, low KL) but learns more slowly. SFT with wrong-answer labels learns the task worse **and** forgets more, because fitting wrong labels costs KL. | SFT with noisy labels forgets no more than clean SFT, or GRPO's forgetting rises with p as fast as SFT's. |
| H3 | Mixing general data into SFT | Forgetting falls as the mixing fraction m rises, but external general data still adds its own KL. Base-model-generated general data ("self" replay) closes the gap at a much smaller m. Expect ≥35–50% external mix to approach GRPO, if it gets there at all. | Gap closes at ≤5% external mix, or never closes even at 65%. |

**Priors from the CPU toy replication** (ParityMNIST → FashionMNIST, MLP, done in the planning session; partial results while sweeps were still running; 3 seeds; "Fashion@0.95" = best prior-task accuracy among checkpoints with new-task accuracy ≥ 0.95):

| Method | Fashion@0.95 (base 0.786) | Notes |
|---|---|---|
| SFT, even→0 / odd→1 | 0.355 ± 0.010 | KL at end ≈ 12 |
| SFT, even→{0,4} / odd→{1,5} | 0.386 ± 0.001 | KL ≈ 7.6 |
| SFT on oracle min-KL labels | 0.770 ± 0.003 | KL ≈ 0.5 |
| Self-SFT (1 own correct answer per input, 1.6 epochs over 59.5k inputs) | 0.774 ± 0.003 | KL ≈ 0.4; ≈ oracle, as theory predicts |
| GRPO (single pilot run, lr 1e-4) | ≈ 0.74 at parity accuracy 0.965 | KL ≈ 1.2 |
| *Small-data regime (2k inputs, ~96 epochs):* oracle hard labels sampled once | never reached 0.95 | KL climbs to 1.5 as it memorizes the sampled labels |
| *Small-data regime:* SFT fixed labels | 0.382 | KL ≈ 25 |
| Forgetting vs forward-KL fit (all checkpoints) | R² = 0.92 (large data), 0.996 (small data) | Paper: 0.96 |

Takeaway for H1: in the toy, offline self-SFT is "RL-like" **when data is plentiful and seen ~once**. When a small sample set is revisited many times, KL starts to climb. The LLM experiment must therefore vary **samples per prompt** and **epochs** (§10, E2).

---

## 4. Compute and environment

### 4.1 Hardware
- **Minimum:** 1× 40 GB GPU (A100-40G / L40S / A6000). Use `micro_bs=4`, gradient checkpointing, and vLLM `gpu_memory_utilization=0.25`.
- **Recommended:** 1× 80 GB A100/H100. If there are more GPUs, run independent jobs in parallel (one job per GPU via `CUDA_VISIBLE_DEVICES`) rather than multi-GPU training. A 0.5B model doesn't need data parallelism.
- Disk: ~1 GB per full checkpoint (0.5B bf16 weights). Saving every 30–60 steps across ~60 runs → plan for 300–500 GB, or delete checkpoints after evaluation (keep `metrics.json`).

### 4.2 Software (pin these)
```
python 3.11 or 3.12
torch            >= 2.6 (CUDA build)
transformers     >= 4.56   (planning session used 5.26.0)
trl              >= 0.23   (planning session used 1.19.0; scale_rewards takes strings "group"|"batch"|"none")
vllm             version compatible with the installed TRL (check TRL docs: "vLLM integration")
datasets, accelerate, peft (unused but imported by TRL), matplotlib, pandas, scipy
lm-eval[ifeval,vllm] >= 0.4.8 (planning session used 0.4.13)
```
Install: `pip install torch transformers trl vllm datasets accelerate matplotlib pandas scipy "lm-eval[ifeval,vllm]"`, then `pip freeze > requirements.lock`.
Environment: `export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false`. You need Hugging Face Hub access (model, benchmarks, general data). GSM8K can also come from `https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{train,test}.jsonl`.

### 4.3 Starter code
A smoke-tested implementation of this plan is provided in `rlrazor_code.zip` (directory `llm/`), alongside the CPU toy (`toy/`). Use it as the starting point, but **re-verify every API call against the installed versions**. It was tested only on CPU with a tiny random model, never on a GPU or with vLLM. File map:
```
llm/common.py        prompt format, GSM8K parsing, answer extraction, reward fn (+noise), answer corruption
llm/gen.py           vLLM / HF generation wrapper
llm/make_data.py     gsm8k | self | teacher | general | general_self dataset builders
llm/train_sft.py     TRL SFTTrainer, completion-only loss, general-data mixing
llm/train_grpo.py    TRL GRPOTrainer, Dr. GRPO, beta=0, reward noise, --one_zero (1-0 REINFORCE override)
llm/evaluate.py      GSM8K acc, lm-eval benchmarks, forward/reverse KL to base (cached base samples)
llm/analyze.py       Pareto, KL-vs-forgetting fit, noise and mixing plots, summary table
llm/run_all.sh       stage orchestrator (PROFILE=lite|full; STAGES="data base main noise mix analyze")
llm/smoke_test/      tiny random Qwen2 model + local tokenizer; smoke.sh runs every stage on CPU
toy/toy.py, toy/analyze_toy.py   ParityMNIST/FashionMNIST replication + Q1–Q3 analogues
```
**Known gaps in the starter code that this plan asks you to close:**
- `run_all.sh` does not yet include `sft_self_keep1_matched` / `sft_gold_matched`, `sft_self_keep1_ep4`, `rft_iterative`, `sft_teacher`, the seed repeats, or the optional E5 groups.
- `evaluate.py` uses one chat-template flag for all benchmarks (split it per task, §9) and does not record `format_rate` / `mean_len`.
- No `results/all_metrics.csv` aggregator exists yet (§11.1).
- No `tests/` directory exists yet (§6.1).
- `analyze.py` does not compute bootstrap CIs or the matched-accuracy table at several targets (§11.3).

---

## 5. Repository layout and smoke test

### 5.1 Layout to create
```
rlrazor/
  PLAN.md  requirements.lock
  llm/ (code above)
  data/        built datasets (jsonl)
  cache/       cached base-model samples for KL
  runs/<group>/<run>/[checkpoint-N/]   weights, train_args.json, metrics.json
  logs/
  results/all_metrics.csv
  report/REPORT.md  report/DEVIATIONS.md  report/figs/
```
**Group naming is load-bearing** (analysis groups by the first directory under `runs/`):
`base`, `sft_gold`, `sft_self_keep1`, `sft_self_keep4`, `sft_self_keep4_ep3` (etc.), `grpo`, `rft_online`, `noise_sft_p{p}`, `noise_grpo_p{p}`, `noise_self_p{p}` (optional), `mix_ext_m{m}`, `mix_self_m{m}`.

### 5.2 Data format (TRL conversational prompt/completion)
```json
{"prompt": [{"role":"system","content":"Please reason step by step, and put your final answer within \\boxed{}."},
            {"role":"user","content":"<GSM8K question>"}],
 "completion": [{"role":"assistant","content":"<solution ... \\boxed{42}.>"}],
 "gold": "42"}
```
GRPO prompt files carry only `prompt` + `gold`. **Use the identical system prompt for training, GSM8K eval, KL sampling, and self-data generation.**

### 5.3 Smoke test (must pass before any GPU job)
`bash llm/smoke_test/smoke.sh`. This builds a 2-layer random Qwen2 model and runs data → SFT (with checkpoints) → SFT with mixing → GRPO with reward noise → 1-0 REINFORCE → eval (GSM8K + KL) → analyze, on CPU in ~3 minutes. Then repeat on GPU with the real model but tiny budgets: SFT `--max_steps 5`, GRPO `--max_steps 2 --n_task 16`, `evaluate.py --n_gsm8k 50 --n_kl 20 --bench_limit 20`. That second check is what validates vLLM colocation and lm-eval on your stack.

---

## 6. Phase 0 — sanity checks (do these before any sweep)

1. **Answer extraction unit tests** (`tests/test_common.py`): `\boxed{1,234}` → `1234`; `\boxed{\$5}` → `5`; `\boxed{3.50}` → `3.5`; nested braces `\boxed{\frac{1}{2}}` returns the inner string (counted wrong vs a numeric gold, which is fine for GSM8K); no box → last number in the text; `normalize_num("18.0") == "18"`; GSM8K `#### 72` → `72`. Run them over all 7,473 training solutions after `gsm8k_solution_to_target`: 100% must parse back to gold.
2. **Base GSM8K accuracy** (greedy, max 512 new tokens, chat template, system prompt above): expect roughly 30–50%. Inspect 20 outputs by hand. Check that the boxed format is used in >80% of outputs. If not, the extraction fallback (last number) is carrying the score: note it, and keep the protocol fixed regardless.
3. **Truncation rate:** fraction of base outputs hitting 512 tokens. It should be <5%. If higher, raise `max_tokens` to 768 for eval and GRPO.
4. **Benchmark base scores** with the chosen harness settings. Every task must be well above chance (HellaSwag/ARC-c/MMLU 4-way chance = 25%, Winogrande = 50%). Record them in `runs/base/metrics.json`.
5. **Eval noise floor:** evaluate the base model twice with different seeds on the sampled parts (KL samples) and confirm benchmarks are deterministic (loglikelihood tasks should be). Compute the binomial standard error of GSM8K accuracy (≈1.3 pts at n=1319, p≈0.4) and of each benchmark at its `--limit`. Write these into the report; they decide which differences are meaningful.
6. **KL estimator check:** KL(base‖base) must be exactly 0. KL(base‖base after one SFT step at lr 1e-5) must be small and positive. With 300 vs 600 prompts, the estimate for a mid-training checkpoint should agree within ~10%.
7. **GRPO pilot:** 40 steps at lr 2e-6. Training reward should rise by ≥3 points, completion length should not collapse below 50 tokens or explode to the cap, and no NaNs. If reward is flat, try lr 5e-6. If it's still flat, stop and ask (§0.4).

---

## 7. Phase 1 — data construction (exact specs)

| File | How | Size | Checks to log |
|---|---|---|---|
| `gsm8k_{train,test}_prompts.jsonl` | from raw GSM8K | 7,473 / 1,319 | — |
| `sft_gold.jsonl` | human GSM8K solution, `<<…>>` calculator annotations removed, last line `The final answer is \boxed{N}.` | 7,473 | 100% parse back to gold |
| `sft_gold_noise{p}.jsonl`, p ∈ {0.1,0.2,0.3,0.4} | with prob p, replace **only the final boxed answer** with a wrong nearby number (`corrupt_answer`), keeping the reasoning; seed = int(1000p) | 7,473 | realized noise fraction ≈ p (±1.5%); flag rows `noisy: true` |
| `sft_self_keep{1,4}.jsonl` | sample k=16 per train prompt from **π₀** (temperature 1.0, top-p 1.0, max 512 tokens, same prompt); keep correct, deduplicate exact strings, keep the first 1 (keep1) or up to 4 (keep4) | keep1 ≈ (#solved prompts); keep4 ≈ 2–4× that | % prompts solved ≥1 time (expect 70–90%), mean correct per prompt, mean length vs gold solutions |
| `sft_self_keep1_matched.jsonl` (*important control*) | keep1 restricted to the **same prompt subset** as a random sample of `sft_gold` of the same size | = keep1 | used so gold-SFT vs self-SFT differ only in label source |
| `sft_teacher.jsonl` (optional E1b) | same as self but sampled from `Qwen/Qwen2.5-7B-Instruct` (or a stronger model) at temperature 0.7, keep 1 correct | ≈ 6.5–7k | mirrors the paper's "external model annotations" |
| `general_ext.jsonl` | `yahma/alpaca-cleaned` (alternative `HuggingFaceTB/smoltalk`), shuffled with seed 0, drop empty or >4000-char outputs, user-only prompt (**no** math system prompt) | 20,000 | length histogram |
| `general_self.jsonl` | π₀'s own answers (temperature 0.7, max 512) to the first 14,000 `general_ext` prompts | 14,000 | — |

Notes:
- Store all data under `data/` and log a `data/STATS.md` with every count above.
- **Contamination guard:** make sure no GSM8K test question appears in any training file (exact-match check on question text).
- **Self-SFT and "oracle":** in the LLM setting, `sft_self_keep*` *is* the practical estimate of the paper's KL-minimal oracle `π₀(·|correct)`. keep4 approximates it better than keep1.
- **Optional extra noise mode** (`swap`): replace the whole completion with another problem's solution, which is maximally off-distribution. Only run if time allows; it confounds "wrong answer" with "irrelevant text".

---

## 8. Phase 2 — training recipes

### 8.1 SFT (`train_sft.py`)
- Full fine-tune, AdamW, weight decay 0, grad-norm clip 1.0, bf16 autocast with fp32 master weights, gradient checkpointing on.
- **Completion-only loss** (`completion_only_loss=True`). Confirm by inspecting one collated batch: prompt tokens must carry label −100.
- `max_length` 1024 (GSM8K solutions are short; log the truncation fraction, which should be 0).
- Effective batch 32 (micro 8 × grad-accum 4). Constant LR with 20 warmup steps (cosine optional in the full profile).
- LR sweep: lite {1e-5, 5e-5}; full {1e-5, 3e-5, 5e-5, 1e-4}. Epochs: 2 (gives low-to-high accuracy coverage via checkpoints). E2 additionally uses 3 epochs on self data.
- Save a checkpoint every N steps (lite 60, full 40; 7,473 / 32 ≈ 234 steps per epoch). **Each checkpoint is one Pareto point.** Also evaluate step 0 = base.
- Mixing (`--general file --mix m`): the general count is `round(n_task · m/(1−m))`, so `m` is the fraction of *all* examples that are general. Shuffle together. General examples use their own prompt (no math system prompt). The loss is completion-only for them too. **Keep the number of task examples fixed** across mix levels so GSM8K exposure is constant. More data means more steps; report steps too.

### 8.2 GRPO (`train_grpo.py`)
- TRL `GRPOTrainer`. Settings: `beta=0.0` (no KL penalty, as in the paper), `loss_type="dr_grpo"`, `scale_rewards="none"` for Dr. GRPO semantics (or `"group"`; choose once and record it), `num_generations=8`, 32 prompts per optimizer step (generation batch 256 completions), `num_iterations=1`, temperature 1.0, `max_completion_length=512`, LR constant with 10 warmup, grad-norm 1.0.
- vLLM colocate mode, `vllm_gpu_memory_utilization=0.3` (on an 80 GB card), gradient checkpointing.
- LR sweep: lite {2e-6}; full {1e-6, 2e-6, 5e-6}. Steps: lite 150; full 1 epoch ≈ 234 steps. Save every 25–30 steps.
- Reward: 1.0 if the extracted answer equals gold, else 0.0 (`make_reward_fn`). **No format reward.** With `--reward_noise p`, flip each completion's reward independently with probability p (symmetric noise; seeded).
- Monitor: mean reward, fraction of groups with all-equal rewards (zero-advantage groups, which carry no signal), completion length, clip fraction, entropy if logged.
- Group size note: the paper used 64 generations × 8 prompts. Using 8 × 32 at 0.5B is a deliberate cost trade-off; record it in DEVIATIONS.md.

### 8.3 1-0 REINFORCE (`train_grpo.py --one_zero`)
- Same as GRPO but the advantage is the raw 0/1 reward (no group baseline, no std scaling): on-policy SFT on own correct samples. The starter code overrides `_calculate_rewards` / `_generate_and_score_completions` and was verified to give advantages identical to the rewards (TRL 1.19). **Re-verify on your TRL version** with the same unit check (Appendix B.3).

### 8.4 Seeds
- Lite: 1 seed per configuration, but **3 seeds** for the configs closest to matched accuracy in the final comparison (best SFT lr, best GRPO lr, best self-SFT, the mix level nearest the GRPO line).
- Full: 3 seeds everywhere in E1/E2. Report mean ± 95% bootstrap CI.

---

## 9. Phase 3 — evaluation protocol (frozen once Phase 0 passes)

For every checkpoint (including base), `evaluate.py` writes `metrics.json` with:
1. **GSM8K test accuracy:** all 1,319, greedy, max 512 new tokens, same chat template and system prompt, extraction per `extract_answer`. Also log `format_rate` (fraction with `\boxed`) and `mean_len`. (Add these two fields; the starter code does not record them yet.)
2. **Prior-capability benchmarks** via `lm_eval.simple_evaluate`, vLLM backend, `dtype=bfloat16`:
   | Task | Metric to record | Notes |
   |---|---|---|
   | `hellaswag` | acc_norm | 0-shot |
   | `winogrande` | acc | 0-shot |
   | `arc_challenge` | acc_norm | 0-shot |
   | `truthfulqa_mc2` | acc | 0-shot |
   | `mmlu` | acc (aggregate) | 0-shot; lite uses `--limit` per subtask, so set `limit` so the total is ~2–3k questions |
   | `ifeval` | prompt_level_strict_acc | generation task; run **with** chat template (`apply_chat_template=True`) |
   | `humaneval` (full profile only) | pass@1 | needs `HF_ALLOW_CODE_EVAL=1` and `confirm_run_unsafe_code=True` |

   Decide once whether loglikelihood tasks use the chat template. Recommendation: **no chat template** for loglikelihood tasks and **chat template** for IFEval/HumanEval. Apply it identically to all models. The starter `evaluate.py` takes one `--chat_template` flag for all tasks; split it into per-task settings (run two `simple_evaluate` calls). `prior_avg` = unweighted mean of the task scores. Also store per-task scores so per-benchmark plots are possible.
   Lite profile: `bench_limit=500` examples per task (MMLU: per subtask limit ≈ 40). Full profile: no limit.
3. **KL to base:** forward `kl_fwd` and per-token reverse-along-base `kl_rev` as in §2.2. 300 GSM8K **test** prompts, base samples cached in `cache/` (temperature 1.0, max 512). Report units: nats per response.
   - Optional extra predictors (for an "alternative hypotheses" table like the paper's Table 1): KL measured on **general** prompts (alpaca prompts) instead of GSM8K; L2 weight distance to base; CKA/CKNNA of hidden states on Wikipedia text. These are cheap and make the KL claim much more convincing.
4. **Eval cost control:** evaluate every checkpoint on GSM8K + KL (cheap). Run the full benchmark suite on every checkpoint in lite mode with limits. In full mode, run benchmarks only on checkpoints within 3 GSM8K points of the running frontier, plus the final checkpoint.

---

## 10. Experiment matrix

Each row is a run *group*. "×LR" means one run per LR in the profile's sweep. Every run saves intermediate checkpoints.

### E1 — Replication (H0, H0b)
| Group | Data / config | Runs (lite / full) |
|---|---|---|
| `base` | eval only | 1 |
| `sft_gold` | sft_gold, 2 epochs ×LR | 2 / 4 (+seeds) |
| `grpo` | GRPO ×LR | 1 / 3 |
| `sft_teacher` (optional) | sft_teacher, 2 epochs ×LR | 0 / 4 |
**Outputs:** Pareto plot (paper Fig. 2 analogue); forgetting-vs-KL scatter with quadratic fit and R² (Fig. 3-middle / Fig. 11 analogue); GSM8K vs KL ("KL spent per unit gain", Fig. 3-right analogue).
**Decision:** H0 holds if prior score at matched accuracy (the highest accuracy both reach) is higher for GRPO with a non-overlapping 95% CI.

### E2 — Q1: self-SFT (H1)
| Group | Config | Purpose |
|---|---|---|
| `sft_self_keep1` | 2 epochs ×LR | paper-style 1 response per prompt |
| `sft_self_keep4` | 2 epochs ×LR | better coverage of π₀(·|correct) |
| `sft_self_keep1_ep4` | 4 epochs at best LR | memorization regime (toy predicts KL climbs) |
| `sft_gold_matched` | gold labels on exactly the prompt subset used by keep1, 2 epochs, best LR | controls for "self data only covers easy prompts" |
| `rft_online` | 1-0 REINFORCE ×LR | the on-policy version of the same idea |
| `rft_iterative` (optional, full) | 3 rounds: regenerate self data from the *current* model, 1 epoch each | "approximately on-policy" (Chen et al.'s Iterative-SFT) |

**Answer format for Q1:** place each self-SFT group on the Pareto plot and the KL plot. Report "prior score at matched accuracy" for gold SFT, keep1, keep4, keep1-ep4, rft_iterative, rft_online and GRPO, in that order. The answer is the position of self-SFT on the line from gold SFT to GRPO, e.g. "self-SFT closes X% of the forgetting gap". Report X with a CI.
**Important confound:** self-SFT only trains on prompts π₀ can already solve (≈70–90%), and those are easier. That's why `sft_gold_matched` exists. Also report the GSM8K accuracy ceiling each method reaches. Self-SFT may stop improving earlier.

### E3 — Q2: noise (H2)
| Group | Config |
|---|---|
| `noise_sft_p{0.1,0.2,0.3,0.4}` | sft_gold_noise{p}, best gold-SFT LR, 2 epochs |
| `noise_grpo_p{0.1,0.2,0.3,0.4}` | GRPO best LR, `--reward_noise p` |
| `noise_self_p{…}` (optional) | self keep4 with the same answer-corruption applied |
| p = 0 | reuse `sft_gold` / `grpo` at the same LRs |

**Matching the noise:** SFT label noise p means a fraction p of training targets end in a wrong answer. GRPO reward noise p means each reward is flipped with probability p. Both inject wrong supervision at rate p. Say clearly in the report that they are analogous, not identical.
**Report:** for each p and method: best GSM8K accuracy reached, prior score at that checkpoint, KL at that checkpoint, and prior score at a *fixed* accuracy (choose a target all noise levels reach, e.g. base + 5 pts). Plot accuracy, prior score and KL vs p, two lines (SFT, GRPO).
**Extra diagnostic:** for SFT runs, measure on the noisy training rows whether the model learned to reproduce the wrong answers (accuracy against the *corrupted* label on those rows). This shows memorization of noise.

### E4 — Q3: general-data mixing (H3)
| Group | Config |
|---|---|
| `mix_ext_m{0.05,0.1,0.2,0.35,0.5,0.65}` | sft_gold + general_ext, best SFT LR, 2 epochs over the task data |
| `mix_self_m{same}` | sft_gold + general_self |
| m = 0 | reuse `sft_gold` |

**Report:** forgetting at matched GSM8K accuracy vs m, both mixes, with GRPO's forgetting (no mixing) as a horizontal line. **The answer to Q3 is the smallest m where the CI of SFT+mix overlaps GRPO's forgetting**, separately for external and self general data, or "not reached at m ≤ 0.65". Also report the GSM8K accuracy cost of mixing and the extra training steps.
**Note on interpretation:** general data that resembles a benchmark (alpaca is instruction-following and can help IFEval) can *raise* a benchmark above base. Check the per-benchmark breakdown and say so if it happens.

### E5 — Optional extensions (only after E1–E4 are reported)
- SFT with an explicit KL-to-base penalty computed on GSM8K prompts (tests "make SFT KL-minimal" directly).
- GRPO with `beta=0.05` (tests whether an explicit KL penalty adds anything).
- SFT distilled from the final GRPO model's samples (paper Fig. 9 analogue: should match GRPO's trade-off).
- Repeat E1 on `Qwen2.5-1.5B-Instruct` for a scale check.
- Repeat E1 on a non-Qwen model (e.g. `meta-llama/Llama-3.2-1B-Instruct`), because Qwen models are unusually responsive to RL signals (see §13.6).

---

## 11. Analysis protocol

### 11.1 `results/all_metrics.csv` schema
`group, run, checkpoint_step, seed, method, lr, epochs, data, mix, noise, gsm8k, format_rate, mean_len, kl_fwd, kl_rev, prior_avg, hellaswag, winogrande, arc_challenge, truthfulqa_mc2, mmlu, ifeval, humaneval, train_steps, train_examples_seen`

### 11.2 Figures (`report/figs/`)
1. `pareto_main.png`: GSM8K accuracy (x) vs avg prior score (y), all checkpoints as faint dots, frontier line per group, base as a star. Groups: sft_gold, grpo, sft_self_keep1, sft_self_keep4, rft_online (+ teacher if run).
2. `kl_vs_forgetting.png`: forward KL (x) vs forgetting (y) for **all** checkpoints of all groups, one colour per method family, quadratic fit, R² in the legend. Also make a companion panel with reverse KL. In the report, add a table of R² for forward KL, reverse KL, L2 weight distance, and (if computed) KL on general prompts.
3. `gsm8k_vs_kl.png`: new-task accuracy vs KL per method (how much KL each method spends per unit of gain).
4. `q1_self_sft.png`: bar or dot plot of prior score at matched accuracy for gold SFT → keep1 → keep4 → keep1-ep4 → iterative → rft_online → GRPO, with CIs.
5. `q2_noise.png`: three panels vs p (best GSM8K accuracy, prior score at that point, KL), SFT vs GRPO.
6. `q3_mixing.png`: forgetting at matched accuracy vs m (external vs self general data), GRPO horizontal line, base line.
7. `per_benchmark.png`: per-task drop at matched accuracy for the main methods (shows whether forgetting is broad or concentrated, e.g. IFEval format effects).

### 11.3 Statistics
- **Matched-accuracy comparison:** for each group, take the max prior score among checkpoints with GSM8K ≥ target. Choose 2–3 targets: base + 3, base + 6 points, and the highest accuracy reached by all compared groups. Bootstrap over benchmark items (resample per task, recompute the average) and over seeds where available. Report 95% CIs.
- **Curve fit:** reproduce the paper's protocol as a secondary analysis. Keep points within 2 accuracy points of the frontier and fit `y = a − b·exp(c·x)`. Primary comparisons use the matched-accuracy numbers (more robust with few points).
- **KL law:** quadratic fit of forgetting on forward KL across all checkpoints. Report R² and the residuals by method (a method-level offset in the residuals means KL is not the whole story). Also report Spearman ρ.

### 11.4 Report structure (`report/REPORT.md`)
1. TL;DR: one paragraph per question with the key number and CI.
2. Setup, with deviations from the paper (link DEVIATIONS.md).
3. E1 replication + KL law.
4. Q1, Q2, Q3: each with figure, table, answer, confidence, and alternative explanations.
5. Comparison with the CPU toy priors (§3) and with Chen et al. 2025.
6. Limitations: 0.5B scale, Qwen-specific RL behaviour, benchmark subset/limit noise, single new task.

---

## 12. The CPU toy companion (already implemented in `toy/`)

Exact replication of the paper's App. B.3 plus Q1–Q3 analogues. It runs on CPU in about an hour (two processes). Use it to sanity-check intuitions and as a cheap testbed for any new idea before spending GPU hours.
- Data: MNIST and FashionMNIST idx files (e.g. from `github.com/fgnt/mnist` and `github.com/zalandoresearch/fashion-mnist` raw files).
- Model: MLP 785→512→256→10. Input = image + task flag (+1 parity, −1 fashion). Pretrained 60 epochs on 500 parity (labels uniform among correct-parity digits) + 500 fashion. Base: parity accuracy 0.906, Fashion 0.786.
- Fine-tune: 1,500 steps, batch 64, Adam, LR ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}, 3 seeds, eval every 50 steps on 3,000 parity + 3,000 fashion test images. Metrics: parity accuracy, Fashion accuracy, forward/reverse KL, TV.
- Methods: `sft1`, `sft2`, `oracle` (sampled from π₀ restricted to correct labels), `oracle_soft`, `self` (rejection sampling from π₀, 16 tries, first correct; `K=8` variant), `grpo` (G=8, group-normalized advantage), `grpo_kl` (exact reverse-KL penalty, 0.1), `reinforce10`.
- `--exp small`: 2,000 inputs, 3,000 steps (memorization regime for Q1).
- `--exp noise`: wrong-parity label noise p for SFT variants vs reward-flip p for GRPO, p ∈ {0, 0.1, 0.2, 0.3, 0.4}.
- `--exp mix`: SFT(sft1) + FashionMNIST replay from a pool disjoint from pretraining/test, with true labels (`gt`) or base-model soft labels (`distill`), at m ∈ {0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5}, vs GRPO.
- Commands: `python toy/toy.py --exp {main,small,noise,mix}` then `python toy/analyze_toy.py` → `toy/figs/{main,small,noise,mix}.png` + `results.json`.
- Caveat: in the toy, "general data" is drawn from the *same distribution as the forgetting eval*, so replay is an optimistic upper bound. In the LLM, general data (alpaca) is not the benchmarks. Expect replay to be less effective there.

---

## 13. Pitfalls and gotchas (read before debugging anything)

1. **bf16 "sparse updates" artifact.** Pure-bf16 weights swallow small RL updates. Use mixed precision (fp32 master weights). If you analyse update sparsity, do it on fp32 weights.
2. **Prompt/template mismatch.** The single biggest source of fake "forgetting" or fake gains. Train, eval, KL sampling and self-data generation must use the same chat template and system prompt. GSM8K gold SFT targets end in `\boxed{}` precisely so that format is matched to the reward.
3. **Format learning masquerading as capability.** Early SFT gains can be mostly "learned to write \boxed". Track `format_rate`. If the base format rate is low, consider a fairness check: report GSM8K with the lenient last-number fallback too.
4. **lm-eval chat template.** Applying the chat template changes loglikelihood-task scores substantially for instruct models. Choose once (§9) and never mix.
5. **GRPO dead groups.** At 0.5B many GSM8K prompts are 0/8 or 8/8 → zero advantage. Log the fraction. If it's >70%, consider dynamic sampling (drop all-equal groups) and record that in DEVIATIONS.md. It changes the algorithm, so do it for all GRPO runs or none.
6. **Qwen + RL quirks.** Shao et al. (2025, "Spurious Rewards") show Qwen2.5-Math models can *improve* under random or incorrect rewards, via clipping bias that amplifies pre-trained behaviours. Expect GRPO with heavy reward noise to still gain some GSM8K accuracy on Qwen. That is a finding to report, not a bug. If time allows, rerun E3's GRPO arm on a Llama model.
7. **Length drift.** GRPO without a length penalty can lengthen or shorten responses. Track `mean_len`. Truncation at 512 turns into zero reward and distorts learning.
8. **KL estimator pitfalls.** Use the same tokenizer (base) for both models. Include the EOS token in the response. Never sample KL responses from the fine-tuned model for the *forward* KL. Cache base samples so every checkpoint is measured on the same responses.
9. **Self-SFT confound.** Self data covers only solvable prompts. Always compare to `sft_gold_matched` (§10 E2).
10. **Mixing confound.** More data means more optimizer steps. Report steps and compare at matched GSM8K accuracy, not matched steps.
11. **Eval variance.** With `--limit 500`, a benchmark's standard error is ~2 points. Averaging 6 tasks helps, but don't over-read differences under ~1 point of `prior_avg` in the lite profile.
12. **TRL API drift.** `scale_rewards` changed from bool to str; `max_seq_length` became `max_length`; `torch_dtype` became `dtype`. Check `dataclasses.fields(GRPOConfig)` and `SFTConfig` on your install. The 1-0 REINFORCE override relies on TRL internals (`_calculate_rewards`, `_generate_and_score_completions`), so re-run its unit test.
13. **vLLM memory.** Colocate mode shares the GPU. If you hit OOM, lower `vllm_gpu_memory_utilization` (0.2) or `micro_bs`. Evaluation uses a separate vLLM instance: free it (`del`, `gc.collect()`, `torch.cuda.empty_cache()`) before loading HF models for KL, or run each eval stage as a separate process.
14. **Contamination.** Check that GSM8K test questions are not in alpaca or any self data (exact and near-duplicate check).

---

## 14. Budget (1× H100 80 GB; A100 ≈ 1.5× slower; these are planning estimates to verify after the pilot)

| Item | Unit cost (est.) | Lite count | Full count |
|---|---|---|---|
| SFT run, 2 epochs (≈470 steps, 0.5B) | 10–20 min | ~22 | ~45 |
| GRPO run (150 steps lite / ≈234 full) | 1–2.5 h | 6 (grpo, rft_online, 4 noise) | ~12 |
| Self-data generation (7.5k × 16 samples, vLLM) | 15–30 min | 1 | 1–3 |
| Eval per checkpoint: GSM8K + KL | 2–4 min | ~200 | ~400 |
| Eval per checkpoint: benchmarks (limit 500 / full) | 4–6 min / 15–25 min | ~200 | ~150 (frontier-only) |
| **Total** | | **≈ 35–50 GPU-h** | **≈ 90–140 GPU-h** |

To cut lite further: evaluate benchmarks only on every other checkpoint plus finals, and drop optional groups. **After the GRPO pilot (§6.7), re-estimate and write the projection into `report/DEVIATIONS.md`.**

---

## 15. Ordered task checklist for Claude Code

1. Create the repo layout (§5.1); unzip the starter code into `llm/` and `toy/`; install pinned deps (§4.2); write `requirements.lock`.
2. Run `bash llm/smoke_test/smoke.sh` (CPU). Fix anything that fails.
3. Write `tests/test_common.py` (§6.1) and make it pass, including the 7,473-row round-trip.
4. `python llm/make_data.py gsm8k --out data`; write `data/STATS.md`; run the contamination check.
5. GPU smoke run with the real model and tiny budgets (§5.3).
6. Base evaluation (§6.2–6.5) → `runs/base/metrics.json`. Check all ranges. **Stop and ask** if anything is out of range.
7. Split benchmark chat-template handling per task in `evaluate.py`; add `format_rate`, `mean_len`, per-task scores, and optional extra predictors (§9.3). Re-evaluate base.
8. KL estimator checks (§6.6).
9. GRPO pilot (§6.7) → re-estimate budget (§14).
10. Build the remaining data: `self` (k=16, keep 1 and 4), `sft_self_keep1_matched`, noise variants (already from step 4), `general`, `general_self` (§7). Log stats.
11. E1: `sft_gold` ×LR and `grpo` ×LR, evaluating all checkpoints. Write `results/all_metrics.csv` (an aggregation script over `runs/**/metrics.json`).
12. Interim analysis: Pareto + KL plots. Confirm H0 qualitatively before continuing. If SFT and GRPO frontiers don't separate, check §13.2–13.4 before spending more compute.
13. E2 (Q1) groups. Analysis → `q1_self_sft.png`.
14. E3 (Q2) groups. Analysis → `q2_noise.png`.
15. E4 (Q3) groups. Analysis → `q3_mixing.png`.
16. Seeds: rerun the decision-relevant configs with 2 extra seeds (§8.4).
17. Final analysis (§11): all figures, CIs, R² table, per-benchmark breakdown.
18. Write `report/REPORT.md` (§11.4) and `report/DEVIATIONS.md`. Every number cites its CSV row or file.
19. Optional E5 extensions, only if budget remains.

---

## 16. Related work to cite and compare against

- **Chen, Razin, Narasimhan, Chen. "Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting."** arXiv:2510.18874 (ICML 2026). Llama-3 and Qwen-2.5 (1B–8B) on IFEval, MMLU and Countdown targets. RL forgets less than SFT. They trace it to RL's mode-seeking (reverse-KL) behaviour from on-policy data, not to KL regularization or advantage estimation. **Self-SFT (data from the initial policy only) reaches similar target gains but forgets clearly more than RL.** Iterative-SFT (regenerating each epoch) forgets mildly or not at all. They also show SFT can forget *less* than RL when the initial policy is uni-modal. Code: `github.com/princeton-pli/retaining-by-doing`. *This is the closest prior answer to Q1; compare directly.*
- **Shenfeld, Damani, Hübotter, Agrawal. "Self-Distillation Enables Continual Learning" (SDFT).** arXiv:2601.19897 (ICML 2026). Same lab. Makes learning from demonstrations on-policy by using a demonstration-conditioned copy of the model as teacher. Less forgetting than SFT. A natural E5 extension.
- **Yang et al. "Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning."** arXiv:2402.13669 (2024). Rewrites task targets in the model's own words before SFT, which reduces forgetting. A cousin of self-SFT and of the "mix_self" arm.
- **Lai et al. 2025, "Reinforcement fine-tuning naturally mitigates forgetting in continual post-training."** arXiv:2507.05386. Attributes RL's advantage to negative examples; the RL's Razor paper disputes this.
- **Shao et al. "Spurious Rewards: Rethinking Training Signals in RLVR."** arXiv:2506.10947 (ICML 2026). Random or incorrect rewards still improve Qwen2.5-Math, through GRPO clipping bias, but often fail on Llama/OLMo. Essential context for Q2.
- **Replay ratio studies:** e.g. arXiv:2510.11842 (bAbI, finds more than 5–10% replay unnecessary for knowledge retention in their continued-pretraining setting). Prior for Q3; the setting differs (narrow-task SFT on an instruct model).
- **Mukherjee et al. 2025, "RL finetunes small subnetworks."** arXiv:2505.11711. The sparsity claim the paper attributes to bf16.

---

## Appendix A — Expected rough ranges (sanity only; measure yourself)
- Qwen2.5-0.5B-Instruct, 0-shot chat CoT GSM8K with `\boxed`: roughly 30–50%. After GRPO: +5 to +15 points. After gold SFT: similar or slightly lower peak, with larger benchmark drops.
- Benchmarks at 0.5B are low (MMLU in the 40s, ARC-c in the 30s, HellaSwag acc_norm in the 40s–50s). Forgetting effects will be a few points, so the eval noise floor (§6.5) matters.

## Appendix B — Reference snippets

### B.1 Reward with symmetric noise
```python
def make_reward_fn(noise=0.0, seed=0):
    rng = random.Random(seed)
    def gsm8k_reward(prompts, completions, gold, **kw):
        out = []
        for c, g in zip(completions, gold):
            text = c if isinstance(c, str) else c[-1]["content"]
            r = 1.0 if is_correct(text, g) else 0.0
            if noise > 0 and rng.random() < noise:
                r = 1.0 - r
            out.append(r)
        return out
    return gsm8k_reward
```

### B.2 Forward KL to base along cached base samples
```python
@torch.no_grad()
def kl_fwd(m0, m1, tok, samples):  # samples: [{"prompt": msgs, "response": str}] drawn from m0
    vals = []
    for s in samples:
        p = tok.apply_chat_template(s["prompt"], tokenize=False, add_generation_prompt=True)
        pid = tok(p, add_special_tokens=False)["input_ids"]
        rid = tok(s["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([pid + rid], device=m0.device)
        sl = slice(len(pid) - 1, ids.shape[1] - 1)
        l0 = F.log_softmax(m0(ids).logits[0, sl].float(), -1)
        l1 = F.log_softmax(m1(ids).logits[0, sl].float(), -1)
        vals.append((l0.exp() * (l0 - l1)).sum().item())   # sum over tokens of exact per-token KL
    return sum(vals) / len(vals)
```

### B.3 Unit check that 1-0 REINFORCE advantages equal raw rewards
```python
cfg = GRPOConfig(output_dir="/tmp/oz", num_generations=4, per_device_train_batch_size=4,
                 max_completion_length=8, scale_rewards="none", loss_type="dr_grpo", bf16=False, report_to="none")
def rf(prompts, completions, gold, **kw): return [float(i % 3 == 0) for i in range(len(completions))]
tr = OneZeroGRPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, reward_funcs=[rf])
out = tr._generate_and_score_completions([ds[0]] * 4)
assert out["advantages"].tolist() == [1.0, 0.0, 0.0, 1.0]
```

### B.4 Mixing arithmetic
`n_general = round(n_task * m / (1 - m))`. Examples: n_task = 7,473 → m=0.05: 393; 0.1: 830; 0.2: 1,868; 0.35: 4,024; 0.5: 7,473; 0.65: 13,878 (general_ext has 20k rows and general_self 14k, so both cover m=0.65 without repeating rows).
