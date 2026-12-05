#!/usr/bin/env bash
# Runs CE-only vs CE+JS (lambda 0.1->0.5), 3 seeds, full 6 epochs. Completed runs (DONE marker) are skipped.
set -u
cd "$(dirname "$0")"
LOG=~/dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/multiseed/multiseed.log
mkdir -p "$(dirname "$LOG")"
for seed in 42 43 44; do
  for obj in ce ce_js; do
    echo "=== START $obj seed $seed $(date '+%F %T')" | tee -a "$LOG"
    python3 stage2_multiseed.py --objective $obj --seed $seed 2>&1 | grep --line-buffered -E "EPOCH|RESULT|Already|Error|error|Traceback|File \"" | tee -a "$LOG"
    echo "=== END $obj seed $seed rc=${PIPESTATUS[0]} $(date '+%F %T')" | tee -a "$LOG"
  done
done
python3 summarize_multiseed.py | tee -a "$LOG"
