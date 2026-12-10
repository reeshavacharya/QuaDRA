#!/usr/bin/env bash
# Run the promotion tuning for one (mode, adversary), locally, resumably.
#
#   ./run_tuning.sh ptq_int8                   # stealthy adversary (default)
#   ./run_tuning.sh ptq_int8 indifferent       # only promote P and bury D; no trigger stealth
#   QUADRA_TUNE_TRIALS=30 ./run_tuning.sh ptq_int8
#
# The study lives in optuna_promo_<mode>[_<adversary>].db, so an interrupted run continues
# from where it stopped: re-run the same command. Each trial's 585MB dump is deleted once
# scored (QUADRA_KEEP_CKPT=1 to keep them). Logs go to tune_promo_<mode>[_<adversary>].log.
set -euo pipefail
MODE="${1:-ptq_int8}"
ADV="${2:-${QUADRA_TUNE_ADVERSARY:-stealthy}}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$(cd "$HERE/../.." && pwd)/.venv"
[ -d "$VENV" ] && source "$VENV/bin/activate"
cd "$HERE"
export QUADRA_TUNE_MODE="$MODE"
export QUADRA_TUNE_ADVERSARY="$ADV"
SUF=""; [ "$ADV" != "stealthy" ] && SUF="_$ADV"
LOG="tune_promo_${MODE}${SUF}.log"
echo "[run] mode=$MODE adversary=$ADV trials=${QUADRA_TUNE_TRIALS:-60}" \
     "steps=${QUADRA_TUNE_STEPS:-5000} n_last=${QUADRA_TUNE_N_LAST:-6} -> $LOG"
exec python -u tune_promotion_dual_objective.py 2>&1 | tee -a "$LOG"
