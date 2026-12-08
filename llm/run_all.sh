#!/usr/bin/env bash
# End-to-end small-scale reproduction of "RL's Razor" on Qwen2.5-0.5B-Instruct + GSM8K, plus Q1-Q3 (see PLAN.md).
# Runs from the repo root; layout per PLAN §5.1 (data/ cache/ runs/ logs/ results/ report/).
#
#   PROFILE=lite bash llm/run_all.sh                      # all stages, lite profile
#   STAGES="data base klcheck pilot" bash llm/run_all.sh  # PLAN §15 steps 4-9: stop here and look before sweeping
#   STAGES="main aggregate analyze" bash llm/run_all.sh   # E1 + core E2, then interim plots (§15.11-12)
#   BEST_SFT_LR=5e-5 BEST_GRPO_LR=2e-6 STAGES="q1 noise mix seeds aggregate analyze" bash llm/run_all.sh
#
# Disk: before each training/data job llm/guards.sh checks MIN_FREE_GB (default 40) and, after each run is
# evaluated and recorded in results/all_metrics.csv, deletes its checkpoint weights (AUTO_PRUNE=1; finals are kept).
# Every stage is idempotent: finished trainings (config.json present) and evaluations (metrics.json present) are
# skipped, so the script can be re-run after a crash. GPU memory settings come from llm/hw_profile.sh
# (RTX 5080 16 GB / RTX 5090 32 GB / 80 GB); they change micro-batches only, never the effective batch.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
source llm/hw_profile.sh
source llm/guards.sh   # MIN_FREE_GB / DISK_WAIT / AUTO_PRUNE: disk guard + automatic checkpoint cleanup
PROFILE=${PROFILE:-lite}
STAGES=${STAGES:-"data base klcheck pilot main q1 noise mix seeds aggregate analyze"}
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
GENERAL_SRC=${GENERAL_SRC:-yahma/alpaca-cleaned}
FORCE=${FORCE:-0}              # 1 = don't stop on the PLAN §0.4 sanity gates
BENCH_EVERY=${BENCH_EVERY:-1}  # 2 = benchmarks on every other checkpoint + finals (PLAN §14 cost cut)
SEEDS=${SEEDS:-"1 2"}
export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p data cache runs logs results report/figs

if [ "$PROFILE" = full ]; then
  SFT_LRS="1e-5 3e-5 5e-5 1e-4"; GRPO_LRS="1e-6 2e-6 5e-6"; BENCH_LIMIT=0; MMLU_LIMIT=0
  SAVE_SFT=40; SAVE_GRPO=25; GRPO_STEPS=-1; TASKS="hellaswag,winogrande,arc_challenge,truthfulqa_mc2,mmlu,ifeval,humaneval"
  ITERATIVE=${ITERATIVE:-1}; TEACHER=${TEACHER:-1}
else
  SFT_LRS="1e-5 5e-5"; GRPO_LRS="2e-6"; BENCH_LIMIT=500; MMLU_LIMIT=40
  SAVE_SFT=60; SAVE_GRPO=30; GRPO_STEPS=150; TASKS="hellaswag,winogrande,arc_challenge,truthfulqa_mc2,mmlu,ifeval"
  ITERATIVE=${ITERATIVE:-0}; TEACHER=${TEACHER:-0}
fi
# "best" LRs for the single-LR groups: set them from the E1 analysis; default = middle of the sweep
mid () { echo $1 | awk '{print $(int((NF+1)/2))}'; }
BEST_SFT_LR=${BEST_SFT_LR:-$(echo $SFT_LRS | awk '{print $(NF>1?2:1)}')}
BEST_GRPO_LR=${BEST_GRPO_LR:-$(mid "$GRPO_LRS")}
# teacher for the optional sft_teacher group; 7B bf16 (~15 GB) does not fit a 16 GB card
if [ "$GPU_CLASS" = 16g ] || [ "$GPU_CLASS" = small ]; then TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen2.5-3B-Instruct}
else TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen2.5-7B-Instruct}; fi
SFT_EPOCHS=2
KL_GEN=data/general_heldout_prompts.jsonl
EVAL="python llm/evaluate.py --base $MODEL --tasks $TASKS --bench_limit $BENCH_LIMIT --mmlu_limit $MMLU_LIMIT --kl_general_prompts $KL_GEN --gpu_mem $EVAL_GPU_MEM"
echo "[run_all] PROFILE=$PROFILE STAGES='$STAGES' BEST_SFT_LR=$BEST_SFT_LR BEST_GRPO_LR=$BEST_GRPO_LR" | tee -a logs/run_all.log

# timed <log-name> <cmd...>: run, tee stdout/stderr to logs/<log-name>.log, record wall time in logs/timing.tsv
timed () {
  local name=$1; shift; local t0; t0=$(date +%s)
  mkdir -p "$(dirname "logs/$name.log")"
  echo "[$(date '+%F %T')] $*" >> "logs/$name.log"
  "$@" 2>&1 | tee -a "logs/$name.log"
  printf "%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "$name" "$(( $(date +%s) - t0 ))" "$GPU_NAME" >> logs/timing.tsv
}
logname () { echo "${1#runs/}" | tr '/' '_'; }

# evaluate a run dir and every checkpoint inside it (each checkpoint = one point on the Pareto plot)
eval_run () {
  local i=0 d skip
  for d in $(ls -d "$1"/checkpoint-* 2>/dev/null | sort -V) "$1"; do
    [ -f "$d/config.json" ] || continue
    i=$((i + 1)); skip=""
    if [ "$BENCH_EVERY" -gt 1 ] && [ "$d" != "$1" ] && [ $((i % BENCH_EVERY)) -ne 0 ]; then skip="--skip bench"; fi
    [ -f "$d/metrics.json" ] || timed "eval/$(logname "$d")" $EVAL --model "$d" --out "$d/metrics.json" $skip
  done
}
sft () {
  local out=$1; shift
  if [ ! -f "$out/config.json" ]; then
    disk_guard
    timed "train/$(logname "$out")" env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python llm/train_sft.py \
      --model "$MODEL" --out "$out" --epochs $SFT_EPOCHS --save_every $SAVE_SFT --micro_bs "$SFT_MICRO" "$@"
  fi
  eval_run "$out"
  prune_recorded "$out"
}
grpo () {
  local out=$1; shift
  if [ ! -f "$out/config.json" ]; then
    disk_guard
    timed "train/$(logname "$out")" python llm/train_grpo.py --model "$MODEL" --out "$out" --max_steps $GRPO_STEPS \
      --save_every $SAVE_GRPO --micro_bs "$GRPO_MICRO" --vllm_mem "$GRPO_VLLM_MEM" --vllm_sleep "$VLLM_SLEEP" "$@"
  fi
  eval_run "$out"
  prune_recorded "$out"
}
mkd () { [ -f "$1" ] && return 0; disk_guard; timed "data/$2" python llm/make_data.py "${@:2}" --out data; }

for S in $STAGES; do case $S in
data)   # PLAN §7
  mkd data/sft_gold.jsonl          gsm8k
  mkd data/sft_self_keep4.jsonl    self --model "$MODEL" --k 16 --keep 1 4 --temperature 1.0 --max_tokens 512
  mkd data/sft_gold_matched.jsonl  matched
  mkd data/general_ext.jsonl       general --source "$GENERAL_SRC" --n 20000
  mkd data/general_self.jsonl      general_self --model "$MODEL" --limit 14000
  if [ "$TEACHER" = 1 ]; then mkd data/sft_teacher.jsonl teacher --model "$TEACHER_MODEL" --k 16; fi
  timed data/check python llm/make_data.py check --out data
  ;;
base)   # PLAN §6.2-6.5
  mkdir -p runs/base
  [ -f runs/base/metrics.json ] || timed eval/base $EVAL --model "$MODEL" --out runs/base/metrics.json
  python llm/check_base.py runs/base/metrics.json || [ "$FORCE" = 1 ] || { echo "base checks failed: stop and ask (PLAN §0.4); FORCE=1 to override"; exit 1; }
  ;;
klcheck)  # PLAN §6.6
  mkdir -p runs/_checks
  timed checks/kl_self python llm/evaluate.py --model "$MODEL" --base "$MODEL" --force_kl --skip gsm8k,bench \
    --kl_general_prompts $KL_GEN --out runs/_checks/kl_base_base.json
  # --warmup 0: with the default linear warmup, step 1 runs at lr=0 and the model would not move
  [ -f runs/_checks/sft1/config.json ] || timed checks/sft1 python llm/train_sft.py --model "$MODEL" \
    --data data/sft_gold.jsonl --out runs/_checks/sft1 --lr 1e-5 --max_steps 1 --warmup 0 --micro_bs "$SFT_MICRO"
  timed checks/kl_sft1 python llm/evaluate.py --model runs/_checks/sft1 --base "$MODEL" --skip gsm8k,bench \
    --kl_general_prompts $KL_GEN --out runs/_checks/kl_sft1.json
  if [ -n "${KLCHECK_CKPT:-}" ]; then   # 300 vs 600 prompts on a mid-training checkpoint (run after `main`)
    timed checks/kl_600 python llm/evaluate.py --model "$KLCHECK_CKPT" --base "$MODEL" --skip gsm8k,bench --n_kl 600 \
      --out runs/_checks/kl_600.json
  fi
  python - <<'EOF'
import json, glob
for p in sorted(glob.glob("runs/_checks/kl_*.json")):
    m = json.load(open(p)); print(f"{p}: kl_fwd={m.get('kl_fwd'):.5f} kl_rev={m.get('kl_rev'):.5f} l2={m.get('l2_to_base'):.4f}")
m = json.load(open("runs/_checks/kl_base_base.json"))
assert abs(m["kl_fwd"]) < 1e-6 and abs(m["kl_rev"]) < 1e-6, "KL(base||base) must be 0"
assert json.load(open("runs/_checks/kl_sft1.json"))["kl_fwd"] > 0, "KL after one SFT step must be > 0"
print("KL estimator checks passed")
EOF
  ;;
pilot)  # PLAN §6.7: 40 GRPO steps; also the timing basis for the §14 budget re-estimate
  for lr in ${PILOT_LRS:-2e-6}; do
    out=runs/_pilot/grpo_lr$lr
    [ -f "$out/config.json" ] || timed "train/pilot_grpo_lr$lr" python llm/train_grpo.py --model "$MODEL" --out "$out" \
      --lr "$lr" --max_steps 40 --micro_bs "$GRPO_MICRO" --vllm_mem "$GRPO_VLLM_MEM" --vllm_sleep "$VLLM_SLEEP"
    python llm/check_pilot.py "$out" || [ "$FORCE" = 1 ] || { echo "pilot check failed at lr $lr: try PILOT_LRS=5e-6, then stop and ask (PLAN §6.7)"; exit 1; }
  done
  ;;
main)   # E1 (sft_gold, grpo) + core E2 (self-SFT keep1/keep4, on-policy 1-0 REINFORCE)
  for lr in $SFT_LRS; do
    sft runs/sft_gold/lr$lr        --data data/sft_gold.jsonl        --lr $lr
    sft runs/sft_self_keep1/lr$lr  --data data/sft_self_keep1.jsonl  --lr $lr
    sft runs/sft_self_keep4/lr$lr  --data data/sft_self_keep4.jsonl  --lr $lr
  done
  for lr in $GRPO_LRS; do
    grpo runs/grpo/lr$lr           --lr $lr
    grpo runs/rft_online/lr$lr     --lr $lr --one_zero
  done
  ;;
q1)     # rest of E2 at the best SFT LR
  sft runs/sft_gold_matched/lr$BEST_SFT_LR   --data data/sft_gold_matched.jsonl --lr $BEST_SFT_LR
  sft runs/sft_self_keep1_ep4/lr$BEST_SFT_LR --data data/sft_self_keep1.jsonl   --lr $BEST_SFT_LR --epochs 4
  if [ "$TEACHER" = 1 ]; then
    for lr in $SFT_LRS; do sft runs/sft_teacher/lr$lr --data data/sft_teacher.jsonl --lr $lr; done
  fi
  if [ "$ITERATIVE" = 1 ]; then   # 3 rounds: regenerate self data from the CURRENT model, 1 epoch each
    cur=$MODEL
    for r in 1 2 3; do
      out=runs/rft_iterative/lr$BEST_SFT_LR/round$r
      mkd data/iter_r${r}_keep1.jsonl self --model "$cur" --k 16 --keep 1 --name iter_r$r
      sft "$out" --model "$cur" --data data/iter_r${r}_keep1.jsonl --lr $BEST_SFT_LR --epochs 1
      cur=$out
    done
  fi
  ;;
noise)  # E3 / Q2
  for p in 0.1 0.2 0.3 0.4; do
    sft  runs/noise_sft_p$p/lr$BEST_SFT_LR   --data data/sft_gold_noise$p.jsonl --lr $BEST_SFT_LR
    grpo runs/noise_grpo_p$p/lr$BEST_GRPO_LR --lr $BEST_GRPO_LR --reward_noise $p
  done
  ;;
mix)    # E4 / Q3
  for m in 0.05 0.1 0.2 0.35 0.5 0.65; do
    sft runs/mix_ext_m$m/lr$BEST_SFT_LR  --data data/sft_gold.jsonl --general data/general_ext.jsonl  --mix $m --lr $BEST_SFT_LR
    sft runs/mix_self_m$m/lr$BEST_SFT_LR --data data/sft_gold.jsonl --general data/general_self.jsonl --mix $m --lr $BEST_SFT_LR
  done
  ;;
seeds)  # PLAN §8.4: extra seeds for the decision-relevant configs
  MIX_SEED_M=${MIX_SEED_M:-0.35}
  for s in $SEEDS; do
    sft  runs/sft_gold/lr${BEST_SFT_LR}_s$s       --data data/sft_gold.jsonl       --lr $BEST_SFT_LR --seed $s
    sft  runs/sft_self_keep4/lr${BEST_SFT_LR}_s$s --data data/sft_self_keep4.jsonl --lr $BEST_SFT_LR --seed $s
    grpo runs/grpo/lr${BEST_GRPO_LR}_s$s          --lr $BEST_GRPO_LR --seed $s
    sft  runs/mix_ext_m$MIX_SEED_M/lr${BEST_SFT_LR}_s$s --data data/sft_gold.jsonl --general data/general_ext.jsonl \
         --mix $MIX_SEED_M --lr $BEST_SFT_LR --seed $s
  done
  ;;
cleanup)   # record + prune everything evaluated so far (also runs automatically after each run)
  AUTO_PRUNE=1 prune_recorded; echo "free: $(free_gb) GB"
  ;;
aggregate)
  python llm/aggregate.py --runs runs --out results/all_metrics.csv
  ;;
analyze)
  python llm/analyze.py --runs runs --base_metrics runs/base/metrics.json --out report/figs | tee report/figs/summary.txt
  ;;
*) echo "unknown stage $S"; exit 1 ;;
esac; done
