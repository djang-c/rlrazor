#!/usr/bin/env bash
# Time-boxed version of run_all.sh: the main result + Q1-Q3 on one RTX 5090 Laptop before a hard deadline.
# Core experiments run first; then extras, most valuable first, each started only if its EMPIRICAL estimate
# (llm/fast_eta.py: rates measured on this machine so far) ends before DEADLINE. Spare time therefore goes to
# more experiments automatically; a slow night drops extras, never core runs.
# Reuses phase-1 outputs of run_all.sh (STAGES="data base klcheck pilot"): data/, runs/_checks, runs/_pilot.
# Results go to runs_fast/ (own base eval: the cheaper eval protocol below must not mix with runs/).
#
#   DEADLINE="2026-12-08 09:30" bash llm/run_fast.sh </dev/null       # re-run after a crash: finished work is skipped
#
# Cuts vs PROFILE=lite (report/DEVIATIONS.md §F): benchmarks limited to 200 items (MMLU 10/subject); SFT LRs {1e-5, 5e-5}
# only; one GRPO LR; noise/mix runs evaluated at a mid checkpoint + final; GRPO noise runs 100 steps; seeds only as extras.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
source llm/hw_profile.sh
source llm/guards.sh
MODEL=${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}
export RUNS=${RUNS:-runs_fast}; R=$RUNS
DEADLINE=${DEADLINE:-"2026-12-08 09:30"}; DEADLINE_TS=$(date -d "$DEADLINE" +%s)
SFT_LRS=${SFT_LRS:-"1e-5 5e-5"}; LR=${BEST_SFT_LR:-5e-5}; GLR=${BEST_GRPO_LR:-2e-6}
TASKS="hellaswag,winogrande,arc_challenge,truthfulqa_mc2,mmlu,ifeval"
BENCH_LIMIT=${BENCH_LIMIT:-200}; MMLU_LIMIT=${MMLU_LIMIT:-10}
SAVE_SFT=${SAVE_SFT:-100}; SAVE_BIG=${SAVE_BIG:-200}; SAVE_GRPO=${SAVE_GRPO:-30}; FINAL=1000000
export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
KL_GEN=data/general_heldout_prompts.jsonl
EVAL="python llm/evaluate.py --base $MODEL --tasks $TASKS --bench_limit $BENCH_LIMIT --mmlu_limit $MMLU_LIMIT --kl_general_prompts $KL_GEN --gpu_mem $EVAL_GPU_MEM"
mkdir -p $R logs results report/figs_fast
log () { echo "[run_fast $(date '+%F %T')] $*" | tee -a logs/run_fast.log; }

# guards.sh's prune_recorded is hardwired to runs/ + results/all_metrics.csv: point it at $R (disk_guard calls this one)
prune_recorded () {
  [ "$AUTO_PRUNE" = 1 ] || return 0
  if ! python llm/aggregate.py --runs $R --out results/fast_metrics.csv > logs/aggregate_last.log 2>&1; then
    echo "[guards] aggregate.py failed (see logs/aggregate_last.log): NOT deleting any checkpoint" | tee -a logs/guards.log
    return 0
  fi
  python llm/prune_ckpts.py --csv results/fast_metrics.csv ${1:+--only "$1"} --yes | tail -1 | sed 's/^/[guards] /' | tee -a logs/guards.log
}

timed () {
  local name=$1; shift; local t0; t0=$(date +%s)
  mkdir -p "$(dirname "logs/fast/$name.log")"
  echo "[$(date '+%F %T')] $*" >> "logs/fast/$name.log"
  "$@" 2>&1 | tee -a "logs/fast/$name.log"
  printf "%s\t%s\t%s\t%s\n" "$(date '+%F %T')" "fast/$name" "$(( $(date +%s) - t0 ))" "$GPU_NAME" >> logs/timing.tsv
}
logname () { echo "${1#$R/}" | tr '/' '_'; }
left_min () { echo $(( (DEADLINE_TS - $(date +%s)) / 60 )); }
# admit <out> <est-min> <core|extra>: core always runs; extras only if the estimate ends before the deadline
admit () {
  local out=$1 est=$2 tier=$3 left; left=$(left_min)
  if [ "$tier" = extra ] && [ "$est" -gt "$left" ]; then
    log "SKIP $out: est ${est} min > ${left} min left"; return 1
  fi
  [ "$tier" = core ] && [ "$est" -gt "$left" ] && log "WARNING core $out est ${est} min > ${left} min left: running anyway"
  log "START $out ($tier, est ${est} min, ${left} min left; $(python llm/fast_eta.py rates | tr '\n' ';' | tr -s ' '))"
}

eval_run () {
  local d steps
  for d in $(ls -d "$1"/checkpoint-* 2>/dev/null | sort -V); do
    [ -f "$d/config.json" ] && [ ! -f "$d/metrics.json" ] && timed "eval/$(logname "$d")" $EVAL --model "$d" --out "$d/metrics.json"
  done
  [ -f "$1/config.json" ] && [ ! -f "$1/metrics.json" ] || return 0
  # final model == last checkpoint when steps are a multiple of save_every: reuse its metrics instead of re-evaluating
  steps=$(python -c "import json;print(json.load(open('$1/train_args.json')).get('total_steps',''))" 2>/dev/null || true)
  if [ -n "$steps" ] && [ -f "$1/checkpoint-$steps/metrics.json" ]; then
    python - "$1" "$steps" <<'EOF'
import json, sys
d, s = sys.argv[1], sys.argv[2]
m = json.load(open(f"{d}/checkpoint-{s}/metrics.json")); m["model"] = d; m["copied_from"] = f"checkpoint-{s}"
json.dump(m, open(f"{d}/metrics.json", "w"), indent=1)
EOF
  else
    timed "eval/$(logname "$1")" $EVAL --model "$1" --out "$1/metrics.json"
  fi
}
# sft <tier> <out> <data> <mix> <save_every> [extra train_sft args]
sft () {
  local tier=$1 out=$2 data=$3 mix=$4 save=$5; shift 5
  local gen=(); [ "$mix" != 0 ] && gen=(--general "${GEN_DATA:-data/general_ext.jsonl}" --mix "$mix")  # GEN_DATA=...: other general data
  if [ "$save" = half ]; then   # one mid-training checkpoint + final: two points per run for matched-accuracy reads
    save=$(python3 -c "import math;n=sum(1 for _ in open('$data'));m=float('$mix');n+=round(n*m/(1-m)) if m else 0;print(math.ceil(math.ceil(n*2/32)/2))")
  fi
  if [ ! -f "$out/config.json" ]; then
    local cap; cap=$(echo "$@" | grep -oP '(?<=--max_steps )\d+' || true)   # estimate a --max_steps run by its cap
    admit "$out" "$(python llm/fast_eta.py sft "$data" "$mix" 2 "$save" $cap)" "$tier" || return 0
    disk_guard
    timed "train/$(logname "$out")" env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python llm/train_sft.py \
      --model "$MODEL" --out "$out" --data "$data" "${gen[@]}" --epochs 2 --save_every "$save" --micro_bs "$SFT_MICRO" "$@"
  fi
  eval_run "$out"; prune_recorded "$out" || true; log "DONE $out"
}
# grpo <tier> <out> <steps> <save_every> [extra train_grpo args]
grpo () {
  local tier=$1 out=$2 steps=$3 save=$4; shift 4
  if [ ! -f "$out/config.json" ]; then
    admit "$out" "$(python llm/fast_eta.py grpo "$steps" "$save")" "$tier" || return 0
    disk_guard
    timed "train/$(logname "$out")" python llm/train_grpo.py --model "$MODEL" --out "$out" --max_steps "$steps" \
      --save_every "$save" --micro_bs "$GRPO_MICRO" --vllm_mem "$GRPO_VLLM_MEM" --vllm_sleep "$VLLM_SLEEP" "$@"
  fi
  eval_run "$out"; prune_recorded "$out" || true; log "DONE $out"
}

# ---- wait for phase 1 (run_all.sh) and check its gates
while ps -eo args | grep -qE '^bash llm/run_all\.sh'; do sleep 60; done
for f in data/sft_self_keep1.jsonl data/sft_self_keep4.jsonl data/general_ext.jsonl $KL_GEN runs/_checks/kl_sft1.json runs/_pilot/grpo_lr$GLR/log_history.json; do
  [ -s "$f" ] || { log "phase 1 incomplete: missing $f (see logs/phase1.out)"; exit 1; }
done
python llm/check_pilot.py runs/_pilot/grpo_lr$GLR || { log "GRPO pilot check failed: stopping (PLAN §6.7)"; exit 1; }
log "phase 1 gates passed; deadline $DEADLINE ($(left_min) min); SFT LR $LR, GRPO LR $GLR"

# ---- base under the fast eval protocol
mkdir -p $R/base
[ -f $R/base/metrics.json ] || timed eval/base $EVAL --model "$MODEL" --out $R/base/metrics.json

# ---- CORE: main result (E1), Q1 (self-SFT), Q2 (noise), Q3 (mixing)
for lr in $SFT_LRS; do sft core $R/sft_gold/lr$lr data/sft_gold.jsonl 0 $SAVE_SFT --lr $lr; done
# teacher SFT = the paper's SFT arm (it used DeepSeek-R1 answers filtered for correctness). Human GSM8K solutions
# make this model WORSE at GSM8K (terse style), so gold SFT never reaches GRPO's accuracy and cannot be compared at
# matched accuracy. Teacher: Qwen2.5-3B-Instruct (~86% GSM8K; run_all.sh's choice below 32 GB), k=4 tries, keep 1 correct.
TEACHER_MODEL=${TEACHER_MODEL:-Qwen/Qwen2.5-3B-Instruct}
if [ ! -s data/sft_teacher.jsonl ]; then
  log "START data/sft_teacher.jsonl (teacher $TEACHER_MODEL, k=4)"
  timed data/teacher python llm/make_data.py teacher --model "$TEACHER_MODEL" --k 4 --out data
  log "DONE data/sft_teacher.jsonl ($(wc -l < data/sft_teacher.jsonl) rows)"
fi
for lr in $SFT_LRS; do sft core $R/sft_teacher/lr$lr data/sft_teacher.jsonl 0 $SAVE_SFT --lr $lr; done

# ---- which SFT data carries Q2/Q3 and the SFT seeds: Q2/Q3 are defined at matched/fixed GSM8K accuracy, so the SFT arm
# must be able to gain accuracy: the (data, lr) with the best GSM8K over teacher and gold SFT (decision logged).
read QGROUP QLR <<<"$(python3 - "$R" "$SFT_LRS" <<'PY'
import glob, json, sys
R, lrs = sys.argv[1], sys.argv[2].split()
base = json.load(open(f"{R}/base/metrics.json"))["gsm8k"]
best = {}  # (group, lr) -> best GSM8K over its checkpoints; the SFT data that gains the most accuracy carries Q2/Q3
for g in ("sft_teacher", "sft_gold"):
    for lr in lrs:
        acc = [json.load(open(p))["gsm8k"] for p in glob.glob(f"{R}/{g}/lr{lr}/**/metrics.json", recursive=True)]
        if acc: best[(g, lr)] = max(acc)
print(*max(best, key=best.get))
PY
)"
QDATA=data/$QGROUP.jsonl
[ -s "$QDATA" ] && [ -n "$QLR" ] || { log "bad Q2/Q3 data choice '$QGROUP' '$QLR'"; exit 1; }
# Q3 asks how much general data removes SFT's forgetting, so the mixing runs use the LR at which $QGROUP SFT forgot
# most (lowest prior_avg at its final model); measured 2026-12-07: teacher lr1e-5 does not forget, lr5e-5 does.
MLR=$(python3 - "$R" "$QGROUP" "$SFT_LRS" <<'PY'
import json, sys
R, g, lrs = sys.argv[1], sys.argv[2], sys.argv[3].split()
print(min(lrs, key=lambda lr: json.load(open(f"{R}/{g}/lr{lr}/metrics.json"))["prior_avg"]))
PY
)
log "Q2 + SFT seeds use $QDATA at lr $QLR; Q3 mixing uses lr $MLR (base GSM8K $(python3 -c "import json;print(round(json.load(open('$R/base/metrics.json'))['gsm8k'],3))"))"
if [ "$QGROUP" = sft_teacher ] && [ ! -s data/sft_teacher_noise0.4.jsonl ]; then (cd llm && python make_noise.py ../data/sft_teacher.jsonl) | tee -a logs/run_fast.log; fi
grpo core $R/grpo/lr$GLR 150 $SAVE_GRPO --lr $GLR
# Q1 at both LRs: teacher SFT already shows the LR decides forgetting, so self-SFT is compared LR for LR
for lr in $SFT_LRS; do sft core $R/sft_self_keep1/lr$lr data/sft_self_keep1.jsonl 0 $SAVE_SFT --lr $lr; done
for lr in $SFT_LRS; do sft core $R/sft_self_keep4/lr$lr data/sft_self_keep4.jsonl 0 $SAVE_BIG --lr $lr; done
for p in 0.2 0.4; do
  sft  core $R/noise_sft_p$p/lr$QLR ${QDATA%.jsonl}_noise$p.jsonl 0 half --lr $QLR
  grpo core $R/noise_grpo_p$p/lr$GLR 100 50 --lr $GLR --reward_noise $p
done
for m in 0.1 0.3 0.6; do sft core $R/mix_ext_m$m/lr$MLR $QDATA $m half --lr $MLR; done
log "CORE DONE"; python llm/aggregate.py --runs $R --out results/fast_metrics.csv > /dev/null || true

# ---- EXTRAS, most valuable first (each only if its measured-rate estimate fits before the deadline)
# Reordered 2026-12-08 04:35 after core: mixing at m = 0.1/0.3/0.6 never reduced forgetting at lr $MLR (all ~ -3 pt,
# same as m = 0), so the finer mixing points (0.45/0.2/0.05) cannot change Q3's answer and were dropped. Added instead:
# a general-data-only SFT control at the same LR and step count as the m = 0 run (does this LR forget whatever the data?).
grpo extra $R/rft_online/lr$GLR 150 $SAVE_GRPO --lr $GLR --one_zero                       # Q1: on-policy 1-0 REINFORCE
grpo extra $R/grpo/lr${GLR}_s1 150 $SAVE_GRPO --lr $GLR --seed 1                          # seed variance, main result
# Q2 in the regime where SFT forgets: core noise SFT runs at lr $QLR, where even clean SFT does not forget
sft  extra $R/noise_sft_p0.4/lr$MLR ${QDATA%.jsonl}_noise0.4.jsonl 0 half --lr $MLR
MSTEPS=$(python3 -c "import json;print(json.load(open('$R/$QGROUP/lr$MLR/train_args.json'))['total_steps'])")
sft  extra $R/sft_general_only/lr$MLR data/general_ext.jsonl 0 $(( (MSTEPS + 1) / 2 )) --lr $MLR --max_steps $MSTEPS  # Q3 control
# Q3 with the BASE model's own answers to the same general prompts (data/general_self.jsonl; PLAN H3's "self replay")
GEN_DATA=data/general_self.jsonl sft extra $R/mix_self_m0.3/lr$MLR $QDATA 0.3 half --lr $MLR
sft  extra $R/$QGROUP/lr${QLR}_s1 $QDATA 0 $SAVE_SFT --lr $QLR --seed 1       # seed variance, main result
sft  extra $R/noise_sft_p0.2/lr$MLR ${QDATA%.jsonl}_noise0.2.jsonl 0 half --lr $MLR
GEN_DATA=data/general_self.jsonl sft extra $R/mix_self_m0.1/lr$MLR $QDATA 0.1 half --lr $MLR
sft  extra $R/noise_sft_p0.1/lr$QLR ${QDATA%.jsonl}_noise0.1.jsonl 0 half --lr $QLR         # Q2: finer noise curve
sft  extra $R/noise_sft_p0.3/lr$QLR ${QDATA%.jsonl}_noise0.3.jsonl 0 half --lr $QLR
sft  extra $R/sft_self_keep1/lr${MLR}_s1 data/sft_self_keep1.jsonl 0 $SAVE_SFT --lr $MLR --seed 1   # seed, Q1
grpo extra $R/noise_grpo_p0.1/lr$GLR 100 50 --lr $GLR --reward_noise 0.1
grpo extra $R/noise_grpo_p0.3/lr$GLR 100 50 --lr $GLR --reward_noise 0.3

python llm/aggregate.py --runs $R --out results/fast_metrics.csv
python llm/analyze.py --runs $R --base_metrics $R/base/metrics.json --out report/figs_fast | tee report/figs_fast/summary.txt
log "ALL DONE ($(left_min) min before deadline)"
