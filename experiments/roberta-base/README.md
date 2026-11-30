# RoBERTa-base for SemEval-2027 DiCo-NLI

This experiment uses **`FacebookAI/roberta-base` (~125M parameters)**, not RoBERTa-large and not DeBERTa-v3.

## Experimental design

Run **two separately initialized models** using the same official training and dev CSVs, random seed, and tokenizer.

1. `standard`: CE classification loss for each labeled ordered phrase pair. No consistency loss.
2. `reversal`: for every unique `pair_id`, tokenize (A,B) and (B,A) through the **same RoBERTa model**. Train with

   `L_total = 0.5 * [CE(f(A,B), y) + CE(f(B,A), Rev(y))] + lambda * MSE(softmax(f(A,B)), Rev(softmax(f(B,A))))`

   `lambda` defaults to 0.5. The 1-row `NEGATIVE_OTHER` cases get reversed dynamically for training. The original CSVs are not edited.

## Official metric definitions

- **Weighted F1**: all four labels and every ordered item (including `NEGATIVE_OTHER`).
- **SoftCons**: fraction of reversible, positive-gold (`EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`) two-item pairs whose predictions satisfy the reversal operator, irrespective of gold accuracy.
- **HardCons**: fraction of these same pairs where **both** ordered predictions equal their gold labels.

Checkpoint selection/early stopping uses dev **weighted F1** with patience 2. The three official metrics are reported side-by-side; selection by weighted F1 does not make it the sole official score. Verify exported CSV against the event's `evaluation_functions` package when available.

## Folder layout

```
experiments/roberta-base/
  train_dico_nli_roberta.py
  metrics.py
  requirements.txt
  tests/test_metrics.py
  data/                           # local CSV files, NOT commit
    dico_nli_train_track1_participant_labeled.csv
    dico_nli_dev_track1_participant_labeled.csv
```

## Colab / Python commands

From the experiment folder:

```
pip install -r requirements.txt
python -m pytest tests -q
python train_dico_nli_roberta.py --mode validate
```

Run **standard first**, then **reversal**. Use a persistent output folder mounted from Google Drive:

```
python train_dico_nli_roberta.py --mode standard --device cuda --epochs 10 --batch-size 1 --grad-accum 4 --eval-batch-size 2 --patience 2 --output-dir /content/drive/MyDrive/DiCo-NLI/roberta-base-v1
python train_dico_nli_roberta.py --mode reversal --device cuda --epochs 10 --reverse-batch-size 1 --grad-accum 4 --eval-batch-size 2 --consistency-weight 0.5 --patience 2 --output-dir /content/drive/MyDrive/DiCo-NLI/roberta-base-v1
```

Or `--mode both` for consecutive experiments in a single process. Separate runs are safer on Colab because disconnects may interrupt the second run. `--resume` is supported only with `standard` or `reversal` (after a completed epoch).

### Saved artifacts

```
roberta-base-v1/
  standard/
    best_model/                  # best weighted F1 checkpoint
    last_checkpoint/state.pt     # optimizer, scaler, epoch etc. (large)
    training_history.csv         # loss + all metrics by epoch
    epoch_metrics_df.csv         # identical per-epoch pandas table
    results_df.csv               # 1-row pandas comparison-ready table
    metrics.json
    official_predictions.csv     # ONLY instance_id,label
    dev_predictions_detailed.csv
    classification_report.txt
    confusion_matrix.csv
    pair_errors.json
  reversal/                      # same independent artifacts
  comparison_df.csv              # one row per finished experiment
```

**Do not commit:** source dataset CSVs unless explicitly licensed for redistribution, pretrained/model weights, optimizer state, or personal secrets. Commit code, unit tests, README and lightweight metrics/results only.

### Resuming a disconnected run

If an experiment saved `last_checkpoint/state.pt`, repeat the same command with `--resume`. Epoch-boundary only: an interrupted epoch is lost; a completed epoch can be restored, including optimizer/scaler state. If saving checkpoint to Drive takes too long, use a suitable faster persistent storage mechanism. Resume only checkpoints created by your own trusted code (PyTorch loading uses pickle). Do not run a new experiment against an existing output directory without deciding whether to resume; use a distinct output path for each experiment configuration.

### Official scorer (separate installation)

Once organizers' `evaluation_functions` module and reference CSV are available:

```
python -m evaluation_functions \
  --gold /path/to/dico_nli_dev_track1_reference.csv \
  --predictions /path/to/standard/official_predictions.csv \
  --output-dir /path/to/standard/official_score
```

Repeat for reversal outputs. The local scoring implementation follows the provided definitions but has not been compared against an installed official scorer.
