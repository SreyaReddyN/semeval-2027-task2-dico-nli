#!/usr/bin/env bash
# Runs the Track 1 reversal notebook: base (5 seeds, stage 2), then large (5 seeds, lr 1e-5, no stage 2).
set -u
cd ~/dico/notebooks
X=~/dico_runs/dico_track1_reversal/executed; mkdir -p $X
STATUS=~/dico_runs/dico_track1_reversal/status.log
echo "=== START base $(date '+%F %T')" >> $STATUS
python3 -m papermill DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb $X/base.ipynb -k python3 > $X/base.papermill.log 2>&1
echo "=== END base rc=$? $(date '+%F %T')" >> $STATUS
echo "=== START large $(date '+%F %T')" >> $STATUS
python3 -m papermill DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb $X/large.ipynb -k python3 \
  -p BACKBONE MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli -p RUN_NAME deberta_v3_large_nli_reversal \
  -p LR 1e-5 -p STAGE2 False -p COMPARE_WITH deberta_v3_base_nli_reversal > $X/large.papermill.log 2>&1
echo "=== END large rc=$? $(date '+%F %T')" >> $STATUS
echo "=== ALL DONE $(date '+%F %T')" >> $STATUS
