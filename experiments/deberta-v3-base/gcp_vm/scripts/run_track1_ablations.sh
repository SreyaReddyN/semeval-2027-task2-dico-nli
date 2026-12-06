#!/usr/bin/env bash
# Ablations of the final recipe: (A) no consistency loss, (B) no NLI pretraining.
set -u
cd ~/dico/notebooks
X=~/dico_runs/dico_track1_reversal/executed; S=~/dico_runs/dico_track1_reversal/status_ablations.log
echo "=== START abl_nocons $(date '+%F %T')" >> $S
python3 -m papermill DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb $X/abl_nocons.ipynb -k python3 \
  -p RUN_NAME abl_deberta_v3_base_nli_lambda0 -p LAMBDA_CONS 0.0 -p COMPARE_WITH deberta_v3_base_nli_reversal > $X/abl_nocons.papermill.log 2>&1
echo "=== END abl_nocons rc=$? $(date '+%F %T')" >> $S
echo "=== START abl_nonli $(date '+%F %T')" >> $S
python3 -m papermill DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb $X/abl_nonli.ipynb -k python3 \
  -p RUN_NAME abl_deberta_v3_base_plain -p BACKBONE microsoft/deberta-v3-base -p COMPARE_WITH deberta_v3_base_nli_reversal > $X/abl_nonli.papermill.log 2>&1
echo "=== END abl_nonli rc=$? $(date '+%F %T')" >> $S
echo "=== ALL DONE $(date '+%F %T')" >> $S
