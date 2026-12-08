#!/usr/bin/env bash
# Restarts run_fast.sh if it dies before "ALL DONE" (a crashed train/eval exits it via set -e; finished work is
# skipped on restart, an interrupted run retrains). At most MAX_RESTARTS restarts, so a deterministic failure stops.
# Restarts use the venv and the tuned memory settings this sweep was started with (hw_profile.sh's defaults for a
# 24 GB card are the conservative 16 GB ones; effective batch sizes are the same either way).
#   setsid nohup bash llm/supervise_fast.sh <scheduler-pid> </dev/null >> logs/supervisor.out 2>&1 &
cd "$(dirname "$0")/.."
source .venv/bin/activate
export SFT_MICRO=${SFT_MICRO:-8} GRPO_MICRO=${GRPO_MICRO:-8} GRPO_VLLM_MEM=${GRPO_VLLM_MEM:-0.30} VLLM_SLEEP=${VLLM_SLEEP:-0} \
       EVAL_GPU_MEM=${EVAL_GPU_MEM:-0.50} GEN_GPU_MEM=${GEN_GPU_MEM:-0.80}
PID=$1; MAX_RESTARTS=${MAX_RESTARTS:-3}; n=0
log () { echo "[supervisor $(date '+%F %T')] $*" | tee -a logs/run_fast.log; }
while true; do
  while kill -0 "$PID" 2>/dev/null; do sleep 30; done
  grep -q '^\[run_fast [0-9: -]*\] ALL DONE' logs/run_fast.log && { log "scheduler finished"; exit 0; }
  # a child left running would fight a restarted scheduler for the GPU: let it end first
  while pgrep -f '^python llm/(train_sft|train_grpo|evaluate)\.py' > /dev/null; do sleep 30; done
  [ "$(date +%s)" -lt "$(date -d '2026-12-08 09:25' +%s)" ] || { log "scheduler died after 09:25: not restarting"; exit 1; }
  [ "$n" -lt "$MAX_RESTARTS" ] || { log "scheduler died again: giving up after $n restarts"; exit 1; }
  n=$((n + 1)); log "scheduler PID $PID exited before the sweep finished (tail of logs/fast.out below): restart $n/$MAX_RESTARTS"
  tail -15 logs/fast.out | sed 's/^/    /' >> logs/run_fast.log
  sleep 60
  setsid bash llm/run_fast.sh </dev/null >> logs/fast.out 2>&1 &
  sleep 5; PID=$(pgrep -nf "^bash llm/run_fast.sh") || { log "restart failed to start"; exit 1; }
done
