#!/usr/bin/env bash
# ModernBERT paired training: lambda 0 vs 0.5, seeds 42-44. Completed runs (DONE marker) are skipped.
set -u
cd "$(dirname "$0")"
LOG=~/dico_runs/modernbert_multiseed/multiseed.log
mkdir -p "$(dirname "$LOG")"
for seed in 42 43 44; do
  for lam in 0 0.5; do
    echo "=== START lam $lam seed $seed $(date '+%F %T')" | tee -a "$LOG"
    python3 modernbert_multiseed.py --lam $lam --seed $seed 2>&1 | grep --line-buffered -E "EPOCH|RESULT|Already|Error|error|Traceback|File \"" | tee -a "$LOG"
    echo "=== END lam $lam seed $seed rc=${PIPESTATUS[0]} $(date '+%F %T')" | tee -a "$LOG"
  done
done
echo "=== ALL DONE $(date '+%F %T')" | tee -a "$LOG"
