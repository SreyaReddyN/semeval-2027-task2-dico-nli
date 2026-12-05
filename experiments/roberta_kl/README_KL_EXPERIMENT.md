# DiCo-NLI RoBERTa-base: symmetric KL experiment

The [Colab negative-class guide](COLAB_NEGATIVE_EXPERIMENTS.md) covers the new controlled ablations. The original trainer is preserved in `train_roberta_kl_baseline.py`.

**Isolated experiment**: does not overwrite `train_dico_nli_roberta.py` or original results.

## Method

- Training units: one `pair_id` each. Positive/reversible groups have two labeled directions; singleton `NEGATIVE_OTHER` groups have exactly one labeled direction.
- Training classification loss: average of original/reversed cross-entropies for positive groups; single cross-entropy for negative groups. `--negative-weight` optionally upweights negative examples.
- Consistency: symmetric KL between the original 4-class distribution and reordered reversed distribution, **only** on positive/reversible training groups. `--kl-weight 0` is an otherwise matched CE-only control.
- AdamW with linear warmup/decay, dropout, gradient clipping, patience-based early stopping on dev Weighted F1.
- Saves all-epoch CSV after each epoch, best checkpoint, best epoch CSV, and an epoch-boundary optimizer/scheduler checkpoint.

## Local setup

Copy `train_roberta_kl.py` into `experiments/roberta-base/` beside the existing `metrics.py`. The `tests` can be placed at `experiments/roberta-base/tests/test_loss.py`.

```bash
cd ~/Documents/semeval-2027-task2-dico-nli/experiments/roberta-base
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests/test_loss.py -q
python train_roberta_kl.py --validate-only
```

### Smoke test (NOT a valid experiment)

```bash
python train_roberta_kl.py --device mps --epochs 1 --max-train-batches 8 \
  --gradient-checkpointing --output-dir ~/Documents/DiCo_NLI_Local_Results/kl_smoke
```

### Matched CE control (A)

```bash
python train_roberta_kl.py --device mps --epochs 12 --patience 3 \
  --kl-weight 0 --negative-weight 1.0 --gradient-checkpointing \
  --output-dir ~/Documents/DiCo_NLI_Local_Results/kl_control
```

### KL consistency (B)

```bash
python train_roberta_kl.py --device mps --epochs 12 --patience 3 \
  --kl-weight 0.1 --negative-weight 1.0 --gradient-checkpointing \
  --output-dir ~/Documents/DiCo_NLI_Local_Results/kl_01
```

### KL + negative weighting (C)

```bash
python train_roberta_kl.py --device mps --epochs 12 --patience 3 \
  --kl-weight 0.1 --negative-weight 1.5 --gradient-checkpointing \
  --output-dir ~/Documents/DiCo_NLI_Local_Results/kl_01_negative_15
```

### Colab

```python
!git clone --branch roberta-base https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git
%cd /content/semeval-2027-task2-dico-nli/experiments/roberta-base
!pip install -r requirements.txt pytest
# Mount Drive, then either copy the train/dev CSVs to data/ or pass explicit --train-csv/--dev-csv.
!python train_roberta_kl.py --device cuda --epochs 12 --patience 3 --kl-weight 0.1 \
  --output-dir /content/drive/MyDrive/DiCo_NLI_Project/roberta_results/kl_01
```

### Resume

Re-run **the exact same command** with `--resume`. Epoch count, dataset paths, and all learning hyperparameters must match the saved checkpoint.

## Output

`epoch_metrics_df.csv` = all completed epochs, `best_epoch_df.csv` = selected epoch, `results_df.csv` = best model summary. `best_model/` holds weights, `last_checkpoint/state.pt` holds optimizer and scheduler state, and `official_predictions.csv` can be fed to the organizers' scoring program. Test with the official scorer before final reporting.

**Research caveat:** The development set is reused for checkpoint selection. Do not treat repeated dev tuning as unbiased held-out evaluation. Compare matched A/B/C runs and, if possible, repeat across random seeds.
