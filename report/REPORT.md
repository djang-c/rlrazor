# RL's Razor at small scale: SFT vs GRPO forgetting on Qwen2.5-0.5B-Instruct / GSM8K

Reproduction of Shenfeld, Pari & Agrawal, *RL's Razor: Why Online Reinforcement Learning Forgets Less*
(arXiv 2509.04259), run in one night on one RTX 5090 Laptop GPU (24 GB) with `llm/run_fast.sh`.
Every number below comes from `results/fast_metrics.csv` (all checkpoints), `results/fast_ci.csv` (paired-bootstrap
CIs vs the base model), `report/tables_fast.md` (generated tables) and `report/figs_fast/` (figures + `summary.json`).
`report/DEVIATIONS.md` §F lists every cut and incident. **Read the limitations (§7) before quoting any number.**

## TL;DR

* **Main result reproduced, in the weak form.** GRPO raises GSM8K by +5 to +7 points (two seeds, CIs exclude 0)
  with no detectable forgetting on six unrelated benchmarks. No SFT configuration (3B-teacher, human, or self
  answers; LR 1e-5 or 5e-5) improves GSM8K significantly. At LR 5e-5 every SFT variant forgets 2–8 points (mostly
  MMLU and IFEval). The paper's "same new-task gain, less forgetting" comparison cannot be made, because SFT never
  gains (§2).
* **Q1, self-SFT: forgets like SFT, not like RL.** At the same LR it behaves like teacher SFT. Training on four
  self-answers per problem at LR 5e-5 forgets the most of any run (−8.2 points). Online sampling is what protects RL,
  not the source of the data (§4).
* **Q2, noise: neither method forgets more because of noise.** With 20% flipped rewards GRPO keeps its gain at matched
  steps. With 40% it falls 4.5 points below base. SFT at lr 1e-5 with 20–40% wrong final answers loses 1–3 points against
  its clean run. At lr 5e-5 it changes nothing (§5).
* **Q3, general-data mixing: no amount is enough at the LR where SFT forgets.** At LR 5e-5, mixing in 10–60% general
  instructions leaves forgetting at about 3 points. So does replaying the model's own general answers, and so does
  training on general data alone. Mixing helps GSM8K, not retention. At LR 1e-5, SFT does not forget measurably, so
  0% general data already matches RL there (§6).
* **KL.** Forgetting tracks KL(π0‖π) measured on held-out *general* prompts (R² 0.85 over 90 checkpoints). It does
  not track KL measured on the *task* prompts (R² 0.08), which is the paper's predictor. GRPO moves the model a lot
  on GSM8K and barely anywhere else (§3).

## 1. Setup

* **Model / task.** Qwen2.5-0.5B-Instruct fine-tuned on the GSM8K train set (7,473 problems). New-task metric: GSM8K
  test accuracy (all 1,319 problems, greedy, `\boxed{}` answer, 512 tokens). Base: **0.491**.
* **Forgetting** ("prior" tasks, never trained on): mean of HellaSwag, WinoGrande, ARC-Challenge, TruthfulQA-MC2
  (200 items each), MMLU (10 items × 57 subjects) and IFEval (200 prompts). Base prior_avg **0.423**. Forgetting =
  drop of this average vs base. CIs: paired bootstrap over items (same items for every model; 4,000 resamples).
* **Methods** (all from the same base model, effective batch fixed):
  * **GRPO** (Dr. GRPO, no KL penalty, β = 0): 32 prompts × 8 samples per step, T = 1, binary correctness reward,
    LR 2e-6, 150 steps (~0.64 epoch). Seeds 0 and 1.
  * **1-0 REINFORCE** (`rft_online`): the same on-policy loop with raw 0/1 rewards as advantages (no group baseline).
  * **SFT**, 2 epochs, batch 32, LR ∈ {1e-5, 5e-5}, on three kinds of targets:
    * `sft_gold`: the human GSM8K solutions (converted to `\boxed{}`).
    * `sft_teacher`: Qwen2.5-3B-Instruct solutions filtered for correctness (k = 4 tries, keep 1). This is the
      paper's set-up (it used DeepSeek-R1 answers filtered for correctness).
    * **Self-SFT** (Q1): the base model's *own* correct answers (k = 16 samples at T = 1): `keep1` = one correct
      answer per solvable problem (6,705 rows), `keep4` = up to four (23,851 rows).
* **KL to the base model**, E_x KL(π0 ‖ π) (forward, as in the paper), summed exactly per token over base-model
  samples (nats per response) at T = 1, in fp32, on two prompt sets: 300 GSM8K test prompts (the paper's predictor: KL *on the new
  task*) and 200 held-out general instructions (alpaca prompts never used in training or mixing).

## 2. Main result: GRPO improves GSM8K without forgetting; SFT does not improve it, and forgets at higher LR

| final model | ΔGSM8K [95% CI] | Δprior_avg [95% CI] |
|---|---|---|
| GRPO, seed 0 | **+7.2** [+4.5, +9.9] | +0.3 [−0.9, +1.5] |
| GRPO, seed 1 | **+5.2** [+2.6, +8.0] | +0.6 [−0.6, +1.8] |
| 1-0 REINFORCE (on-policy) | +1.0 [−1.6, +3.6] (best ckpt +3.3) | −0.1 [−1.4, +1.2] |
| SFT teacher, lr 1e-5 | −1.7 [−4.5, +0.9] (best ckpt +1.4, n.s.) | −0.5 [−2.1, +1.0] |
| SFT teacher, lr 1e-5, seed 1 | −2.0 [−4.6, +0.6] | −0.9 [−2.5, +0.6] |
| SFT teacher, lr 5e-5 | −20.6 [−23.6, −17.8] | **−3.4** [−5.5, −1.2] |
| SFT gold (human solutions), lr 1e-5 | −15.5 [−18.5, −12.7] | +0.4 [−1.4, +2.1] |
| SFT gold, lr 5e-5 | −25.8 [−28.7, −23.0] | **−3.1** [−5.6, −0.5] |

(points; Δ vs base; paired-bootstrap CIs over benchmark items. Full table: `report/tables_fast.md`.)

* **GRPO learns the task without forgetting**, in both seeds: +5 to +7 points of GSM8K (CIs exclude 0), prior
  score unchanged (CIs include 0, half-width ≈ 1.2 points). Paired against the best SFT model (teacher, lr 1e-5):
  GRPO is +9.0 points better on GSM8K [+6.2, +11.6], with no detectable difference in forgetting (+0.8 [−0.8, +2.4]). Against the second teacher seed: +9.2 [+6.6, +11.8] on GSM8K and +1.2 [−0.4, +2.9] in prior score.
* **No SFT configuration improved GSM8K significantly.** For this already instruction-tuned model, the targets are
  the problem. Human GSM8K solutions are terse; training on them removes the model's step-by-step format and
  makes it *worse* at GSM8K (−15 to −26 points). Correct 3B-teacher solutions keep it level at lr 1e-5.
* **At lr 1e-5 SFT does not forget; at lr 5e-5 every SFT dataset forgets** (2.3–8.2 points, CIs exclude 0), and
  GSM8K collapses too. 5e-5 is simply too large for full fine-tuning of this 0.5B model. Training loss on the
  model's *own* samples rises (0.23 → 0.33 in the first 30 steps; at lr 1e-5 it stays at 0.22–0.25), so the
  update itself is destructive, whatever the data.
* **The paper's matched-accuracy comparison (PLAN H0) cannot be made above the base accuracy**, because no SFT run
  gets there. The best SFT checkpoint anywhere is 0.506 (teacher, lr 1e-5, step 400: +1.4 points, CI includes 0),
  and GRPO's checkpoints reach 0.545–0.563 at the base model's prior score. GRPO's Pareto frontier therefore
  dominates SFT's, and H0 holds in that weaker form. The strong
  form ("at equal new-task gain, SFT forgets more") is untestable here, because SFT shows no gain at all.
* Forgetting at lr 5e-5 is concentrated in **MMLU and IFEval** (e.g. self-SFT keep4: MMLU −17.9, IFEval −13.0;
  HellaSwag/WinoGrande/TruthfulQA move within noise). See the per-benchmark table.

![Pareto](figs_fast/pareto.png)

## 3. Does forgetting follow the KL to the base model?

The paper's predictor is the forward KL to the base model measured *on the new task's inputs*. Both KL columns
are nats per response, averaged over prompts, on responses sampled from the base model.

* **KL on the task prompts does not predict forgetting here.** Over all 90 evaluated checkpoints (every method,
  final and intermediate), a quadratic fit of prior-score drop on KL measured on GSM8K prompts gives
  **R² = 0.08** (Spearman ρ = 0.28). GRPO breaks the relation. Its KL on GSM8K prompts (≈ 112) is larger than that
  of any LR 1e-5 teacher or self SFT run (19–28) and most LR 5e-5 runs (60–76), yet it forgets nothing. Forward KL on base samples
  is large when the policy sharpens and drops the base model's wrong solution paths, which is what reward
  maximisation does.
* **KL on held-out general prompts does predict it:** R² = 0.85, ρ = 0.80. On those 200 alpaca instructions (never
  trained on), GRPO's KL is 4.1–4.5 and 1-0 REINFORCE's is 5.6. LR 1e-5 SFT reaches 13–33 and LR 5e-5 SFT 110–276.
* **So the razor's mechanism holds in a modified form:** on-policy RL changes the model only where it is trained
  and leaves the rest of its distribution where it was. SFT, including SFT on the model's own samples, spreads its
  change everywhere.
* **Caveat:** general-prompt KL is close to what the benchmarks measure, so part of this correlation is expected.
  Unlike the paper's predictor, it cannot be computed from the new task alone.

![KL vs forgetting](figs_fast/kl_vs_forgetting.png)

## 4. Q1: SFT on the model's own correct answers forgets like SFT, not like RL

| final model | ΔGSM8K [95% CI] | Δprior_avg [95% CI] | KL general prompts |
|---|---|---|---:|
| GRPO (on-policy), seed 0 / 1 | +7.2 / +5.2 | +0.3 / +0.6 (n.s.) | 4.1 / 4.5 |
| 1-0 REINFORCE (on-policy, `rft_online`) | +1.0 [−1.6, +3.6] | −0.1 [−1.4, +1.2] | 5.6 |
| self-SFT keep1, lr 1e-5 | −1.1 [−3.7, +1.4] | −0.4 [−1.9, +1.1] | 13.0 |
| self-SFT keep4, lr 1e-5 | +1.3 [−1.4, +3.9] | +0.6 [−1.2, +2.3] | 29.8 |
| self-SFT keep1, lr 5e-5 | −18.6 [−21.4, −15.8] | **−2.3** [−4.5, −0.1] | 135.0 |
| self-SFT keep4, lr 5e-5 | −13.6 [−16.5, −10.8] | **−8.2** [−10.8, −5.6] | 275.7 |
| teacher SFT, lr 1e-5 / 5e-5 (reference) | −1.7 / −20.6 | −0.5 / **−3.4** | 15.5 / 156.8 |

**Answer: like SFT.** Training on the model's own correct answers tracks teacher SFT at the same LR, not RL:
* At lr 1e-5 it neither forgets nor improves the task (like teacher SFT).
* At lr 5e-5 it forgets significantly, and the four-answers-per-problem variant (1,492 steps vs 420 for keep1) forgets more than
  any other run in the sweep (−8.2 points).

The on-policy methods (GRPO, 1-0 REINFORCE) do not forget, yet the data is drawn from the same distribution at the
start: the base model's correct answers. The difference is *offline vs online*. Self-SFT keeps pushing up the
probability of a fixed set of samples for 2 epochs, and its KL to the base model on general prompts grows 3–67×
larger than GRPO's. The on-policy methods resample from the current model every step. This matches Chen et al.
(2025) and the PLAN's hypothesis H1 in its "drifts toward SFT" regime, not the toy prior where one pass over
plentiful self-data stayed RL-like. More samples per prompt (keep4) did **not** move self-SFT toward RL: at
lr 1e-5 it is the only SFT variant with a (non-significant) GSM8K gain, but at lr 5e-5 it forgets the most.
The "closes X% of the gap" number from the PLAN is undefined here: at the matched accuracy that GRPO reaches
(0.534), no SFT run exists.

## 5. Q2: label noise (SFT) vs reward noise (GRPO)

**Noise model.**
* SFT label noise: a fraction p of the teacher rows get a wrong final answer close to the gold one. The reasoning is
  kept and only the last `\boxed{}` changes.
* GRPO reward noise: each binary reward is flipped with probability p.
* p ∈ {0.2, 0.4}. The noisy GRPO runs are 100 steps long (clean: 150), so they are compared with the clean run's
  checkpoints at steps 90 and 120.

| | clean | p = 0.2 | p = 0.4 |
|---|---|---|---|
| GRPO GSM8K (step 100 vs clean step 90 / 120) | 0.516 / 0.551 | 0.518 | 0.447 |
| GRPO Δprior vs base | +0.0 / +0.0 | −0.7 [−1.8, +0.5] | +0.5 [−0.4, +1.5] |
| SFT lr 1e-5 GSM8K (final) | 0.474 | 0.447 | 0.460 |
| SFT lr 1e-5 Δprior vs base | −0.5 [−2.1, +1.0] | −0.4 [−1.9, +1.0] | −1.2 [−2.8, +0.4] |
| SFT lr 5e-5 GSM8K (final) | 0.285 | 0.300 | 0.290 |
| SFT lr 5e-5 Δprior vs base | −3.4 [−5.5, −1.2] | −3.7 [−6.1, −1.4] | −4.0 [−6.4, −1.7] |

* **Forgetting: noise does not make either method forget more.** Paired noisy-minus-clean differences in prior
  score:
  * GRPO, vs clean step 90: −0.7 [−1.6, +0.4] (p 0.2) and +0.6 [−0.6, +1.7] (p 0.4).
  * SFT lr 1e-5: +0.1 [−0.9, +1.0] (p 0.2) and −0.7 [−1.7, +0.2] (p 0.4).
  * SFT lr 5e-5, p 0.4: −0.6 [−2.4, +1.1]; p 0.2: −0.3 [−2.0, +1.3].
* **New-task accuracy: GRPO tolerates 20% reward noise.** At matched steps it equals the clean run at step 90 (+0.2
  [−2.3, +2.8]). It is 3.3 points below clean step 120, and its best checkpoint is 0.531 at step 50. It is still
  better than any SFT model. At 40% the expected learning signal shrinks to (1 − 2p) = 0.2 of the clean one, the
  run drifts *below* base (−4.5 [−7.1, −1.9]), and its advantage over SFT is gone (0.447 vs 0.460).
* **SFT degrades mildly.** It loses 2.7 [−4.9, −0.5] (p 0.2) and 1.4 [−3.6, +0.8] (p 0.4) points against clean
  SFT. The ordering is not monotone in p, which is within seed variation (GRPO's two seeds differ by 2.0 GSM8K points (0.563 vs 0.544); teacher SFT's two seeds differ by 0.2 points at the final model and 2.1 at their best checkpoints).
* **Answer.** For retention, both hold up equally (no noise effect is detectable). For the new task, GRPO holds up
  better at moderate noise (20%). It is hurt more than SFT at heavy noise (40%), because the corrupted reward is its
  only training signal, while noisy SFT still imitates correct reasoning in every row.

![noise](figs_fast/noise.png)

## 6. Q3: how much general data must be mixed into SFT?

The question presumes an SFT run that forgets.

**At LR 1e-5, SFT does not forget measurably** (−0.5 [−2.1, +1.0]), so 0% general data already matches GRPO there.
But that SFT run does not learn the task either.

**At LR 5e-5, SFT forgets 3.4 points.** There we added general instructions:
* external general data, `yahma/alpaca-cleaned` (text-davinci-003 answers), at m = 0.1, 0.3 and 0.6 of the training
  rows;
* "self replay" at m = 0.1 and 0.3: the base model's own answers to the same alpaca prompts.

The math rows are kept fixed, so higher m means more steps. A control trains on general data only, at the same LR
for the same 454 steps.

| SFT lr 5e-5 | steps | GSM8K | Δprior vs base | Δprior vs no mixing (paired) |
|---|---:|---:|---|---|
| m = 0 (teacher data only) | 454 | 0.285 | −3.4 [−5.5, −1.2] | — |
| m = 0.1 alpaca | 504 | 0.299 | −2.8 [−5.1, −0.5] | +0.6 [−1.5, +2.8] |
| m = 0.3 alpaca | 646 | 0.349 | −3.4 [−5.7, −1.1] | −0.1 [−2.3, +2.1] |
| m = 0.6 alpaca | 1132 | 0.334 | −3.2 [−5.5, −0.7] | +0.2 [−2.0, +2.5] |
| m = 0.3 self replay | 646 | 0.353 | −4.8 [−7.1, −2.5] | −1.5 [−3.6, +0.7] |
| m = 0.1 self replay | 504 | 0.292 | −2.5 [−4.9, −0.0] | +0.9 [−1.3, +3.1] |
| general data only (m = 1) | 454 | 0.094 | −3.5 [−5.7, −1.4] | −0.2 [−2.3, +2.0] |
| GRPO (reference) | 150 | 0.563 | +0.3 [−0.9, +1.5] | |

* **No fraction closes the gap to RL.** Forgetting stays at 2.5 to 5 points at every m, and every CI excludes 0. None
  of the mixes differs from unmixed SFT.
* **Even 100% general data forgets as much as math SFT,** while destroying GSM8K (0.094). The base model's own
  general answers do not help either.
* **So at this LR, forgetting is caused by the size of the full-parameter update, not by a lack of general data.**
  Mixing does help the new task: GSM8K +6.4 [+3.6, +9.2] at m = 0.3 against no mixing, probably because diluting
  the math steps shrinks the effective update on them.
* **The PLAN's matched-accuracy version of Q3 is undefined.** No mixed run reaches GRPO's accuracy, or even the base
  model's.
* **Answer at this scale:** with an SFT LR small enough not to damage the model, no mixing is needed. With one that
  does damage it, no amount of mixing (up to 100%) brings forgetting down to RL's level.

![mixing](figs_fast/mixing.png)

## 7. Limitations (read before quoting)

* **Scale.** One 0.5B model, one task, one night on one laptop GPU. The paper's claim is about larger models and
  longer training.
* **Small benchmarks.** Prior benchmarks are subsets: 200 items each, MMLU 570, IFEval 200. The 95% CI on prior_avg
  is about ±1.2–2.4 points, so forgetting below about 1.5 points cannot be detected. GSM8K uses the full 1,319-item
  test set.
* **Seeds.** Mostly single seeds. GRPO and teacher SFT at LR 1e-5 have two (GRPO's two seeds differ by 2.0 GSM8K points (0.563 vs 0.544); teacher SFT's two seeds differ by 0.2 points at the final model and 2.1 at their best checkpoints). Differences of 2–3 GSM8K
  points between single runs (for example the noise ordering) are within seed variation.
* **Hyperparameters.**
  * One GRPO LR (2e-6, chosen by the pilot).
  * Two SFT LRs (1e-5 and 5e-5) and nothing in between. An LR at which SFT both learns GSM8K and forgets may exist,
    and only that would allow the paper's matched-accuracy comparison.
  * GRPO ran 150 steps (0.64 epoch) against SFT's 2 epochs. The noisy GRPO runs ran 100 steps.
* **Data.** The teacher is Qwen2.5-3B-Instruct, not DeepSeek-R1. The human GSM8K solutions differ in format from
  the model's style, which explains part of the gold-SFT GSM8K loss.
* **KL.** Estimated on 300 GSM8K and 200 general prompts with one base-model sample each. It is a single-sample
  Monte-Carlo estimate over responses (exact over the vocabulary).
* **Q3** was run at LR 5e-5 only, and self replay only at m = 0.1 and 0.3.
* **Run incidents** (DEVIATIONS §F). Between 20:25 and 05:41 runs used smaller micro-batches with the same effective
  batch, so only speed changed. §F also covers the scheduler restarts, how interrupted runs were handled, and
  which planned runs were cut.

## 8. Reproduce

```bash
bash setup.sh                                        # env (uv, vLLM, lm-eval), GPU check
STAGES="data base klcheck pilot" bash llm/run_all.sh # data (gold/self/general), base eval, KL check, GRPO pilot
SFT_MICRO=8 GRPO_MICRO=8 GRPO_VLLM_MEM=0.30 VLLM_SLEEP=0 bash llm/run_fast.sh </dev/null   # this sweep (~13 h)
python llm/aggregate.py --runs runs_fast --out results/fast_metrics.csv
python llm/bootstrap_ci.py --runs runs_fast --out results/fast_ci.csv
python llm/analyze.py --runs runs_fast --base_metrics runs_fast/base/metrics.json --out report/figs_fast
python llm/report_tables.py --metrics results/fast_metrics.csv --ci results/fast_ci.csv --out report/tables_fast.md
```

## Appendix: all final models

See `report/tables_fast.md` (final model and best-GSM8K checkpoint of every run, and per-benchmark changes).
