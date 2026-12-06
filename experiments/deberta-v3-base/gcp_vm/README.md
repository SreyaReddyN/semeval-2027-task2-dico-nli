# DeBERTa-v3-base two-stage runs on a GCP VM (NVIDIA L4)

These runs use the **original two-stage notebook protocol** (the `colab_pipeline/notebooks/` Colab notebooks one folder up), run on a GCP VM rather than Colab. They are separate from `train.py` / `analyze.py` in `../colab_pipeline/`, which use a held-out val split.

> **Protocol caveat:** here the checkpoint is selected on the **official dev set** (best single-direction weighted F1), so every dev score below is optimistic. The scores are valid for comparing runs with one another, but not as unbiased test estimates. The `train.py` pipeline avoids this.

## Question

Does the Jensen–Shannon reversal-consistency term (CE+JS) improve on paired CE training alone (CE-only), when both start from the same Stage 1 checkpoint?

## Setup

- **Stage 1**: `microsoft/deberta-v3-base`, plain CE, 8 epochs, LR 2e-5. Best epoch 7, dev weighted F1 0.8375 (model.safetensors md5 `2a70d654…`). Every Stage 2 run below starts from this checkpoint.
- **Stage 2**: paired training (each example together with its reverse; 1,283 matched reverses + 476 synthesized = 1,759 pairs). Settings: LR 5e-6, pair batch 2 × accumulation 4, 6 epochs, max length 128, fp16.
  - **CE-only**: `loss = 0.5·(CE_ab + CE_ba)`
  - **CE+JS**: `loss = CE + λ·JS(p_ab, reverse(p_ba))`, with λ ramped linearly from 0.1 to 0.5 over training
- **Multi-seed runs** (`scripts/stage2_multiseed.py`): seeds 42, 43, 44 for each objective, **full 6 epochs with no early stopping** so that λ reaches 0.5, and the best epoch by dev F1 kept. The code is the notebooks' code; only the seed and the early stopping differ.
- **Inference**: *single* uses the given (text1, text2) order. *Bidirectional* averages p(a,b) with the label-reversed p(b,a).
- All scores come from the official scorer (`evaluation_functions`).

**Reproducibility check:** seed 42 reproduces the earlier single-seed control and CE+JS runs exactly (same per-epoch F1 and the same official scores).

## Results (dev, official scorer)

### Per run

| Run | Best epoch | F1 single | SoftCons single | HardCons single | F1 bidir | SoftCons bidir | HardCons bidir |
|---|---|---|---|---|---|---|---|
| Stage 1 (CE) | 7 | 0.8375 | 0.8664 | 0.8195 | 0.8306 | 0.8953 | 0.8375 |
| CE-only, seed 42 | 2 | 0.8317 | 0.8773 | 0.8195 | 0.8360 | 0.9206 | 0.8520 |
| CE-only, seed 43 | 2 | 0.8346 | 0.8881 | 0.8303 | 0.8286 | 0.9170 | 0.8412 |
| CE-only, seed 44 | 3 | 0.8277 | 0.8664 | 0.8087 | 0.8220 | 0.8917 | 0.8231 |
| CE+JS, seed 42 | 2 | 0.8345 | 0.8773 | 0.8231 | 0.8387 | 0.9242 | 0.8556 |
| CE+JS, seed 43 | 2 | 0.8346 | 0.8881 | 0.8303 | 0.8286 | 0.9170 | 0.8412 |
| CE+JS, seed 44 | 3 | 0.8277 | 0.8664 | 0.8087 | 0.8247 | 0.8953 | 0.8267 |

### Mean ± std over 3 seeds

| Objective | F1 single | SoftCons single | HardCons single | F1 bidir | SoftCons bidir | HardCons bidir |
|---|---|---|---|---|---|---|
| CE-only | 0.8313 ± 0.0035 | 0.8773 ± 0.0108 | 0.8195 ± 0.0108 | 0.8288 ± 0.0070 | 0.9097 ± 0.0157 | 0.8387 ± 0.0146 |
| CE+JS | 0.8323 ± 0.0040 | 0.8773 ± 0.0108 | 0.8207 ± 0.0110 | 0.8307 ± 0.0072 | 0.9122 ± 0.0150 | 0.8412 ± 0.0144 |
| **Paired difference (CE+JS − CE)** | +0.0009 ± 0.0016 | +0.0000 ± 0.0000 | +0.0012 ± 0.0021 | +0.0018 ± 0.0016 | +0.0024 ± 0.0021 | +0.0024 ± 0.0021 |

### How often the two objectives disagree (out of 660 dev items)

| Seed | Single | Bidirectional |
|---|---|---|
| 42 | 2 | 2 |
| 43 | 0 | 0 |
| 44 | 0 | 2 |

## Findings

1. **JS has no measurable effect in this setup.** For each seed, the selected CE+JS and CE-only checkpoints differ on at most 2 of 660 dev items, and on seed 43 their predictions are identical. Every paired difference is smaller than the variation between seeds.
2. **Why: dev-F1 selection picks early epochs, while λ is still small.** Every run peaks at epoch 2 or 3 (λ ≈ 0.2–0.3) and then declines. JS only starts to change predictions in epochs 4–6, and those epochs are never selected. Paired CE alone also drives the training reversal gap almost as low as JS does (final-epoch train JS 0.0020–0.0029 with or without the term).
3. **The consistency gain comes from paired training plus bidirectional inference, not from JS.** Bidirectional inference raises SoftCons by 0.025–0.047 in every run. Its effect on F1 depends on the seed (about +0.004 for seed 42, −0.003 to −0.006 for seeds 43 and 44).
4. **NEGATIVE_OTHER stays the weak class**: F1 0.66–0.69 in all runs (see `results/official_scores_all_runs.csv`).

If JS is to be tested further, the obvious next run is a **fixed λ** (for example 0.5 from step 0) or a larger λ. That way the term acts during the epochs that are actually selected.

## Layout

| Path | Content |
|---|---|
| `scripts/stage2_multiseed.py` | One Stage 2 run: `--objective ce\|ce_js --seed N [--lambda-end 0.5]` |
| `scripts/run_multiseed.sh` | Runs all 6 jobs in sequence, skipping finished ones |
| `scripts/summarize_multiseed.py` | Mean ± std and paired differences |
| `scripts/expand_predictions.py` | Expands the compact predictions file into a CSV |
| `notebooks/GCP_CHANGES.md` | The GCP notebooks are the Colab notebooks in `../notebooks/` with only the paths changed; this file lists the exact changes |
| `results/official_scores_all_runs.csv` | Every run × inference mode: weighted F1, SoftCons, HardCons, macro F1, NEGATIVE_OTHER F1 |
| `results/dev_predictions_compact.json` | Dev predictions of every run × inference mode, one label-code string per `<run>__<mode>` (E = EQUIVALENCE, F = FORWARD_ENTAILMENT, B = BACKWARD_ENTAILMENT, N = NEGATIVE_OTHER). Run `python3 scripts/expand_predictions.py` to write `results/dev_predictions_all_runs.csv` (one row per dev item, one column per run; add `--full-labels` for full label names) |
| `results/multiseed/<run>/` | `run_config.json`, `history.csv` (per-epoch loss, JS, λ, dev F1 in both modes), `best_summary.json`, `results.json`, `scores_{single,bidirectional}.json` |
| `results/multiseed/summary_mean_std.csv`, `all_runs.csv`, `multiseed.log` | Aggregates and the run log |
| `results/stage1_ce_only/`, `stage2_ce_only_control/`, `stage2_ce_js/` | The earlier single-seed runs (the control early-stopped at epoch 5; CE+JS stopped at epoch 3) |

The `scores_*.json` files are the official scorer output with the `pair_errors` list removed. To rebuild that list, run the official scorer on the predictions. Model weights (about 740 MB each) are not committed. They are on the VM under `~/dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/`.

### Reproducing

The scripts expect the official task repo at `~/SemEval-2027-Task-2-DiCo-NLI` and the Stage 1 checkpoint at `~/dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/stage1_ce_only/best_model`. Each run takes about 16 minutes on an L4.

```bash
bash scripts/run_multiseed.sh        # all 6 runs, then the summary
python3 scripts/stage2_multiseed.py --objective ce_js --seed 45 --lambda-end 1.0   # a single extra run
```

## Track 1 reversal system (final system)

A DeBERTa-v3 NLI model trained on both orders of each pair, with the label reversed for the swapped order, and decoded jointly over both orders at test time. Scored with the official scorer.

| Path | What it is |
|---|---|
| `notebooks/DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb` | Trains all seeds, picks the best seed, saves it as `final_model/` and scores it. Runs in Colab or on any GPU machine; all settings are in the parameters cell. |
| `notebooks/build_track1_reversal_notebook.py` | Generates the notebook above. |
| `scripts/run_track1_reversal.sh` | Base run (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, 5 seeds, stage 2), then large (5 seeds, LR 1e-5, no stage 2), via papermill. |
| `scripts/run_track1_ablations.sh` | Ablations: no consistency loss (λ = 0), and plain `microsoft/deberta-v3-base` without NLI pretraining. |
| `scripts/paper_analysis.py` | Significance tests, error analysis, confusion matrices and training curves from the saved dev outputs. |
| `results/track1_base_nli_reversal/` | Main system. Like the other `track1_*` run folders: `config.json`, `summary.json`, `per_seed_results.csv`, final-model scores (`final_scores_{single,joint}/`), and per seed `history.csv`, `result.json` and scores. |
| `results/track1_large_nli_reversal/`, `results/track1_abl_lambda0/`, `results/track1_abl_plain_deberta/` | Large model and the two ablations. |
| `results/track1_paper_analysis/` | Tables written by `paper_analysis.py`. |

The scripts assume the VM layout (notebook in `~/dico/notebooks/`, outputs in `~/dico_runs/dico_track1_reversal/<run name>/`, task repo at `~/SemEval-2027-Task-2-DiCo-NLI`); adjust the paths to run elsewhere. On the VM the run folders are named `deberta_v3_base_nli_reversal`, `deberta_v3_large_nli_reversal`, `abl_deberta_v3_base_nli_lambda0` and `abl_deberta_v3_base_plain`. Model weights, per-seed log-probabilities, raw prediction CSVs and executed notebooks are not in the repo.

## ModernBERT multi-seed runs and blends

`scripts/modernbert_multiseed.py` (run with `scripts/run_modernbert_multiseed.sh`) trains ModernBERT with λ = 0 and λ = 0.5 for seeds 42–44, and `scripts/summarize_modernbert_multiseed.py` summarizes them. `scripts/modernbert_seed_ensemble.py` and `scripts/deberta_seed_ensemble.py` build seed ensembles and DeBERTa/ModernBERT blends. Summary tables and per-run configs, histories and scores are in `results/modernbert_multiseed/`.
