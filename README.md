# SemEval 2027 Task 2: DiCo-NLI (Directional Consistency in Fine-Grained NLI)

Our team's system for [SemEval 2027 Task 2 (DiCo-NLI)](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI), English Track 1.

This `main` branch holds the **selected final model**: an NLI-pretrained DeBERTa-v3-base, trained on both directions of every pair, with joint decoding. Every other experiment is on its own branch (see [Where to find everything](#where-to-find-everything)).

## The task in brief

Given an ordered pair of short phrases (A, B), predict one of four labels:

| Label | Meaning | Reversed label for (B, A) |
|---|---|---|
| `EQUIVALENCE` | A and B mean the same thing | `EQUIVALENCE` |
| `FORWARD_ENTAILMENT` | A entails B, but not the other way | `BACKWARD_ENTAILMENT` |
| `BACKWARD_ENTAILMENT` | B entails A, but not the other way | `FORWARD_ENTAILMENT` |
| `NEGATIVE_OTHER` | Any other relation | (excluded from the consistency metrics) |

Each reversible pair appears in both directions. Systems are scored with the official scorer on three metrics:
- **Weighted F1**: item-level classification quality.
- **SoftCons**: whether the predictions for (A, B) and (B, A) are compatible under the reversal rule, regardless of the gold label.
- **HardCons**: whether both directions are predicted correctly.

Data: 3,042 training and 660 development items (English Track 1). They come from PhrasIS (image captions and news headlines).

## Selected model and results

**DeBERTa-v3-base (NLI-pretrained) + reversal-aware training + joint decoding**, seed 42.

### Comparison of each model family's selected model (official dev set, ×100)

| Selected model | Weighted F1 | SoftCons | HardCons | Avg. |
|---|---:|---:|---:|---:|
| RoBERTa, JD* | 79.76 | 90.61 | 79.42 | 83.26 |
| **DeBERTa, NLI + JD (this branch)** | **84.62** | **96.75** | **90.25** | **90.54** |
| ModernBERT, paired CE | 81.16 | 93.50 | 85.92 | 86.86 |

JD = joint decoding. *See the paper for details of the RoBERTa variant.

### Selected DeBERTa model in detail ([`results/final_model/`](results/final_model/))

| System | Decoding | Weighted F1 | SoftCons | HardCons |
|---|---|---:|---:|---:|
| **Seed 42 (selected model)** | joint | **84.62** | **96.75** | **90.25** |
| Seed 42 | single direction | 84.25 | 91.34 | 87.36 |
| Mean ± std over 5 seeds (42–46) | joint | 84.08 ± 1.52 | 94.15 ± 2.06 | 87.94 ± 1.39 |
| Mean ± std over 5 seeds | single direction | 83.80 ± 1.12 | 90.54 ± 1.15 | 85.70 ± 0.98 |
| 5-seed ensemble (comparison only) | joint | 86.14 | 93.50 | 88.81 |

Per-label F1 of the selected model: EQUIVALENCE 83.9, FORWARD_ENTAILMENT 90.8, BACKWARD_ENTAILMENT 89.6, NEGATIVE_OTHER 65.9 ([`results/error_analysis/per_class.csv`](results/error_analysis/per_class.csv)).

### Ablations and comparison (mean of 5 seeds, joint decoding)

| Configuration | Weighted F1 | SoftCons | HardCons | Folder |
|---|---:|---:|---:|---|
| Final recipe (NLI-pretrained base + consistency loss) | 84.08 | 94.15 | 87.94 | [`results/final_model/`](results/final_model/) |
| Without the consistency loss (λ = 0) | 84.64 | 93.86 | 88.38 | [`results/ablations/no_consistency_loss/`](results/ablations/no_consistency_loss/) |
| Without NLI pretraining (plain `microsoft/deberta-v3-base`) | 81.66 | 95.31 | 87.73 | [`results/ablations/no_nli_pretraining/`](results/ablations/no_nli_pretraining/) |
| DeBERTa-v3-**large** (NLI-pretrained), same recipe, no stage 2 | 83.57 | 93.79 | 87.51 | [`results/comparison/deberta_v3_large/`](results/comparison/deberta_v3_large/) |

What this shows: NLI pretraining gives the largest gain in Weighted F1 (about +2.4 points). Joint decoding raises SoftCons and HardCons without retraining. The consistency loss gives no reliable extra gain. NEGATIVE_OTHER is the weakest label.

**Evaluation note:** the test labels are hidden until the official evaluation phase, so all scores are on the official development set. Epochs and the final seed were selected on that same set, which makes these scores somewhat optimistic. They are reliable for comparing systems, but are not an unbiased estimate of test performance.

## Method

1. **Backbone:** [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli), a DeBERTa-v3-base already fine-tuned on MNLI, FEVER-NLI and ANLI. Its 3-label head is replaced with a new 4-label head, and the whole model is fine-tuned.
2. **Reversal-aware training:** every training pair is fed as (A, B) and as (B, A), with the reversed gold label for (B, A).
   Loss = cross-entropy for both directions + 1.0 × symmetric KL between p(·|A,B) and the label-reversed p(·|B,A).
3. **Training:** AdamW, lr 2e-5, weight decay 0.01, 16 pairs (32 inputs) per step, max length 64, up to 10 epochs with patience 3. An optional stage 2 (lr 5e-6, up to 6 epochs) is kept only if it improves the dev score. For seed 42, stage 1 (epoch 2) was kept.
4. **Joint decoding:** label = argmax over l of log p(l | A,B) + log p(rev(l) | B,A). This guarantees that the two directions of a pair are compatible.
5. **Selection:** for epochs and for the final seed, the highest mean of the three official scores (Weighted F1, SoftCons, HardCons) under joint decoding.
6. **No leakage:** the model only sees `text1` and `text2`. Instance IDs, `pair_id` and the links between the two directions of a pair are never used for training or prediction. The reversed input is built by swapping the two texts.
7. **External data:** public NLI data (MNLI, FEVER-NLI, ANLI), through the pretrained checkpoint only.

## Repository structure (this branch)

```
.
├── README.md                          this file
├── requirements.txt                   Python packages
├── notebooks/
│   ├── train_deberta_nli_reversal.ipynb   training + evaluation notebook for the final model (Colab or any GPU machine)
│   └── build_notebook.py                  script that generates the notebook above
├── scripts/
│   ├── run_final_model.sh             runs the notebook for the final model (base) and the large comparison
│   ├── run_ablations.sh               runs the two ablations (no consistency loss, no NLI pretraining)
│   └── error_analysis.py              error analysis and significance tests on saved dev outputs
└── results/
    ├── final_model/                   selected model: per-seed results, chosen seed, ensemble, official scores
    │   ├── final_model.json           which seed was chosen and its scores
    │   ├── per_seed_results.csv       all 5 seeds, joint and single decoding
    │   ├── summary.json               full config, per-seed results, summary, ensemble
    │   ├── ensemble_results.csv       seed ensemble (comparison only)
    │   ├── final_scores_joint/        official scorer output for the selected model (joint)
    │   ├── final_scores_single/       official scorer output for the selected model (single)
    │   └── seed42/ … seed46/          per-seed training history and official scores
    ├── ablations/
    │   ├── no_consistency_loss/       same recipe with λ = 0
    │   └── no_nli_pretraining/        same recipe from plain microsoft/deberta-v3-base
    ├── comparison/
    │   └── deberta_v3_large/          same recipe with the NLI-pretrained DeBERTa-v3-large
    └── error_analysis/                confusion matrices, per-class scores, error types, misclassified examples
```

Model weights (about 0.7 GB) are not stored in the repository. The notebook saves them when it runs (`SAVE_MODELS = True`).

## How to run

**On Google Colab (simplest):**
1. Open [`notebooks/train_deberta_nli_reversal.ipynb`](notebooks/train_deberta_nli_reversal.ipynb) in Colab and choose *Runtime → Change runtime type → GPU*.
2. *Runtime → Run all.* The notebook installs its packages, downloads the official data and scorer from the task repository, trains 5 seeds, scores them with the official scorer, and selects the final model.
3. Outputs go to Google Drive (`dico_runs/dico_track1_reversal/<RUN_NAME>/`).

Set `SMOKE = True` in the **Parameters** cell for a quick end-to-end test (64 training rows, 2 seeds).

**On a Linux GPU machine:**
```bash
pip install -r requirements.txt
bash scripts/run_final_model.sh      # final model (base, 5 seeds) + large comparison
bash scripts/run_ablations.sh        # ablations
```
The scripts run the notebook with [papermill](https://papermill.readthedocs.io/) and write to `~/dico_runs/dico_track1_reversal/`.

**Reproducing the ablations by hand:** change only the Parameters cell.

| Run | Parameter changes |
|---|---|
| No consistency loss | `LAMBDA_CONS = 0.0` |
| No NLI pretraining | `BACKBONE = 'microsoft/deberta-v3-base'` |
| DeBERTa-v3-large | `BACKBONE = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'`, `LR = 1e-5`, `STAGE2 = False` |

**Error analysis:** `python3 scripts/error_analysis.py` reads the saved run outputs in `~/dico_runs/dico_track1_reversal/` (produced by the runs above) and writes the tables in `results/error_analysis/`.

## Team and work distribution

| Member | Work | Branch(es) |
|---|---|---|
| Sreya Reddy | DeBERTa-v3-base: original two-stage notebooks, GCP multi-seed runs, the **selected final model** on this branch, its ablations and error analysis. ModernBERT experiments. | `deberta-v3-base` (`gcp_vm/`), `modernbert` |
| Vishva Bhupathi | RoBERTa experiments (KL consistency, negative-class experiments, grouped ablation), DeBERTa-v3-large pipeline | `roberta-base`, `research/roberta-grouped-ablation`, `deberta-v3-large` |
| Aravind | DeBERTa-v3-base: Colab pipeline with a held-out validation protocol (plain vs NLI-pretrained start, Stage 2 consistency-loss and NEGATIVE_OTHER-augmentation study, NEGATIVE_OTHER threshold, seed ensembles), and the NLI + reinforcement-learning notebook | `deberta-v3-base` (`colab_pipeline/`, `nli_rl/`) |

## Where to find everything

Each model family has its own branch. On GitHub, use the **branch selector** (top left of the file list, labelled `main`) to switch branches. From the command line:

```bash
git clone https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git
cd semeval-2027-task2-dico-nli
git branch -r                         # list all branches
git checkout deberta-v3-base          # switch to a branch
```

| Branch | What it contains | Start here |
|---|---|---|
| `main` (this one) | Selected final model: code, results, ablations, error analysis | this README |
| `deberta-v3-base` | All DeBERTa-v3-base experiments | `experiments/deberta-v3-base/` |
| ↳ `gcp_vm/` | Two-stage CE / CE+JS multi-seed runs and the reversal-aware NLI runs (source of this branch's files) | `gcp_vm/README.md`, `gcp_vm/results/official_scores_all_runs.csv` |
| ↳ `colab_pipeline/` | Held-out-validation pipeline: 10 runs (plain vs NLI-pretrained start, Stage 2 2×2 study, NEGATIVE_OTHER threshold, ensembles) | `colab_pipeline/README.md`, `colab_pipeline/results/results.md` |
| ↳ `nli_rl/` | NLI-pretrained DeBERTa + reinforcement-learning stage | `nli_rl/README.md` |
| `modernbert` | ModernBERT-base: baseline, reversal-aware paired training, JS consistency loss, bidirectional inference | `README.md`, `notebooks/`, `docs/findings.md` |
| `roberta-base` | RoBERTa-base: classification loss, reversal training with KL divergence, negative-class experiments | `experiments/roberta-base/README.md` |
| `research/roberta-grouped-ablation` | RoBERTa: grouped ablations, negative-class objectives, calibration | `experiments/roberta_research/README.md` |
| `deberta-v3-large` | DeBERTa-v3-large training pipeline | `experiments/deberta-v3-large/README.md` |

## Acknowledgements

Task, data and official scorer: [SemEval 2027 Task 2 organizers](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI). Data is derived from PhrasIS.
