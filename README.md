# RL's Razor at small scale

A small-scale reproduction of *RL's Razor: Why Online Reinforcement Learning Forgets Less* (Shenfeld, Pari &
Agrawal, arXiv 2509.04259). Qwen2.5-0.5B-Instruct is fine-tuned on GSM8K with SFT and with GRPO, and forgetting
is measured on six unrelated benchmarks. The study also asks three follow-up questions: self-SFT, label/reward
noise, and general-data mixing.

**→ Read the report: [`report/REPORT.md`](report/REPORT.md)**

| Question | Answer (details and CIs in the report) |
|---|---|
| Main result | GRPO gains +5 to +7 GSM8K points with no detectable forgetting. No SFT run improves GSM8K, and at LR 5e-5 every SFT variant forgets 2–8 points. |
| Q1: SFT on the model's own correct answers | Forgets like SFT, not like RL. Online sampling, not the source of the data, is what protects RL. |
| Q2: label noise vs reward noise | Neither causes extra forgetting. GRPO tolerates 20% flipped rewards; at 40% it drops below the base model. |
| Q3: general data mixed into SFT | At the LR where SFT forgets, no fraction is enough, including general data alone. At LR 1e-5, SFT does not forget. |
| KL predictor | Forgetting tracks KL to the base model on general prompts (R² 0.85), not on task prompts (R² 0.08). |

## Where things are

| Path | Contents |
|---|---|
| `report/REPORT.md` | Write-up: setup, results, limitations, how to reproduce |
| `report/tables_fast.md`, `report/figs_fast/` | Generated tables and figures |
| `report/DEVIATIONS.md` | Every deviation from `PLAN.md`; §F covers this run |
| `results/` | All metrics (`fast_metrics.csv`), bootstrap CIs (`fast_ci*.csv`), run logs |
| `runs_fast/` | Per-checkpoint metrics, per-item benchmark results and training args (model weights not included) |
| `llm/` | Data, training (`train_sft.py`, `train_grpo.py`), evaluation, sweep scheduler (`run_fast.sh`), analysis |
| `PLAN.md` | The original experimental plan |

Setup: `bash setup.sh`. The commands that reproduce the sweep are in §8 of the report.
