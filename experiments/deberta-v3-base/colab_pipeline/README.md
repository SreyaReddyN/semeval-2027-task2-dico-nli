# DiCo-NLI (SemEval 2027 Task 2): DeBERTa experiments

Code for training and evaluating DeBERTa models on DiCo-NLI (directional consistency in fine-grained NLI).

| File | What it does | Needs a GPU? |
|---|---|---|
| `train.py` | Trains one or more experiments and saves a small results folder per run | Yes (Colab T4) |
| `analyze.py` | Combines all runs: bidirectional decoding, NEGATIVE_OTHER threshold, seed ensembles, final tables | No |
| `dico_data.py` | Shared helpers: data loading, held-out split, decoding, official scorer | No |

The official task repository (data + scorer) is cloned automatically on first use.

`notebooks/` holds the earlier two-stage Colab notebooks for DeBERTa-v3-base. `colab_runs/` holds the Colab notebooks (with outputs) that ran this pipeline, `runs/` the saved per-run results (no model weights) and `results/` the output of `analyze.py`.

## Evaluation protocol

- **Train**: official train split minus a held-out 15% (`val`), grouped by `pair_id` so both directions of a pair stay together.
- **Val**: used for checkpoint selection (best weighted F1) and for tuning the NEGATIVE_OTHER threshold.
- **Dev**: the official dev split. It is never used for any choice, so we treat it as our test set.
- All scores come from the official scorer: Weighted F1, SoftCons, HardCons.

## Running on Colab

Runtime → Change runtime type → **T4 GPU**. Then run these cells:

```python
# 1. Get the code and install packages (no runtime restart needed)
!git clone -b deberta-v3-base https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git
%cd semeval-2027-task2-dico-nli/experiments/deberta-v3-base/colab_pipeline
!pip install -q -r requirements.txt
```

```python
# 2. Save results to Google Drive so they survive a disconnect
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/dico_runs'
```

```python
# 3. Smoke test (~2-3 min): checks the whole pipeline on a tiny subset. Run it first in every new Colab account.
!python train.py --smoke --out {OUT}
```

```python
# 4. Real experiments (see the plan below)
!python train.py --exp base base_s2_cejs base_s2_ce base_s2_cejs_noflip base_s2_ce_noflip --seeds 42 --out {OUT}
```

```python
# 5. Zip the results to download them (small: no model weights)
!cd /content/drive/MyDrive && zip -qr dico_runs.zip dico_runs
```

If Colab disconnects, run the same command again. Finished runs are skipped, and an unfinished run restarts from the beginning.

**Switching Colab accounts:** each account has its own Drive. Download `dico_runs.zip` from each account, then unzip all of them into one local `runs/` folder (the run folder names never clash).

## Analysing results (laptop or Colab, no GPU)

```bash
python analyze.py --runs runs --out results
```

This writes `results/results.md` (tables), `results/all_results.csv`, `results/seed_summary.csv`, and the predictions + official `scores.json` (confusion matrix, pair errors) for every system and decoding method under `results/systems/`.

## Experiments

`python train.py --list` shows all of them.

| Name | What it tests |
|---|---|
| `base` | Baseline: DeBERTa-v3-base, plain cross-entropy |
| `base_s2_cejs` | + Stage 2 with JS consistency loss and synthetic flipped NEG copies (original teammate setup) |
| `base_s2_ce` | + Stage 2 without the JS loss (control: is it the loss, or just more training?) |
| `base_s2_cejs_noflip` | + Stage 2 with JS, without synthetic NEG copies |
| `base_s2_ce_noflip` | + Stage 2 without JS, without synthetic NEG copies |
| `mnli_base` | Start from DeBERTa-v3-base already trained on MNLI/FEVER/ANLI |
| `large` | DeBERTa-v3-large |
| `mnli_large` | DeBERTa-v3-large already trained on NLI data |
| `mdeberta` | Multilingual mDeBERTa-v3-base, for `--track 2/3/4` |

The four `base_s2_*` runs reuse the Stage 1 model trained by `base` (cached in `_cache/`, on local disk). Run them **in the same Colab session as `base`**, so all five share one Stage 1 model.

### Suggested order

1. `--smoke`
2. `--exp base base_s2_cejs base_s2_ce base_s2_cejs_noflip base_s2_ce_noflip --seeds 42`
3. `--exp mnli_base --seeds 42`
4. (optional) `--exp large mnli_large --seeds 42`
5. The best experiment with `--seeds 1 2` (seed 42 already done), for mean ± std and an ensemble
6. `python analyze.py`

Each run prints seconds per epoch, so the first run tells you how long the rest will take.

## Output of one run (`runs/<exp>__t<track>__s<seed>/`)

| File | Content |
|---|---|
| `config.json` | All settings, best epochs, environment, runtime |
| `history.csv` | Per-epoch training loss and val scores |
| `probs.json` | Probabilities for every val/dev item, in both directions (used by `analyze.py`) |
| `val_reference.csv` | Gold file for the held-out val split, in the official scorer format |
| `scores.json` | Quick official scores: val/dev × single/bidirectional |
| `official/` | Official scorer outputs for dev (predictions, confusion matrix, pair errors) |
| `done.json` | Marks the run as finished |
