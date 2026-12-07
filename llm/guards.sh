# Sourced by run_all.sh: disk guard + automatic checkpoint cleanup.
#
#   MIN_FREE_GB=40   free space required (on the filesystem holding runs/) before any training / data job starts.
#                    One SFT run writes ~8-16 fp32 checkpoints of ~2 GB before they are evaluated and pruned.
#   DISK_WAIT=1      when space is still short after cleanup: 1 = pause and re-check every 5 min (free space and it
#                    continues by itself), 0 = exit (re-run the same command later; every stage resumes).
#   AUTO_PRUNE=1     after a run's checkpoints are all evaluated AND recorded in results/all_metrics.csv, delete their
#                    weight files (metrics, configs, per-item eval files are kept). Final run dirs are kept.
#                    0 = keep everything (e.g. to run the 300-vs-600-prompt KL check on a mid-training checkpoint).
MIN_FREE_GB=${MIN_FREE_GB:-40}
DISK_WAIT=${DISK_WAIT:-1}
AUTO_PRUNE=${AUTO_PRUNE:-1}

free_gb () { mkdir -p runs; df -Pk runs | awk 'NR==2 {print int($4 / 1048576)}'; }

# record every evaluated checkpoint in the CSV, then delete weights under $1 (default: everything recorded)
prune_recorded () {
  [ "$AUTO_PRUNE" = 1 ] || return 0
  if ! python llm/aggregate.py --runs runs --out results/all_metrics.csv > logs/aggregate_last.log 2>&1; then
    echo "[guards] aggregate.py failed (see logs/aggregate_last.log): NOT deleting any checkpoint" | tee -a logs/guards.log
    return 0
  fi
  python llm/prune_ckpts.py --csv results/all_metrics.csv ${1:+--only "$1"} --yes | tail -1 | sed 's/^/[guards] /' | tee -a logs/guards.log
}

disk_guard () {
  local need=$MIN_FREE_GB have
  have=$(free_gb)
  [ "$have" -ge "$need" ] && return 0
  echo "[guards] $(date '+%F %T') only ${have} GB free (< ${need} GB): pruning recorded checkpoints" | tee -a logs/guards.log
  prune_recorded
  while :; do
    have=$(free_gb)
    [ "$have" -ge "$need" ] && { echo "[guards] ${have} GB free: continuing" | tee -a logs/guards.log; return 0; }
    if [ "$DISK_WAIT" != 1 ]; then
      echo "[guards] still only ${have} GB free: stopping. Free space (or move runs/) and re-run the same command." | tee -a logs/guards.log
      exit 3
    fi
    echo "[guards] $(date '+%F %T') still only ${have} GB free: paused, re-checking in 5 min (Ctrl-C is safe)" | tee -a logs/guards.log
    sleep 300
  done
}
