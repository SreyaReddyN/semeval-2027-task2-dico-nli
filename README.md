# SemEval 2027 Task 2: DiCo-NLI (Directional Consistency in Fine-Grained NLI)

**Team 11.** Our system for [SemEval 2027 Task 2 (DiCo-NLI)](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI), English Track 1.

**Contents:** [1. The problem](#1-the-problem) · [2. Where the code is](#2-where-the-code-is) · [3. The best model](#3-the-best-model-on-the-main-branch) · [4. Final results](#4-final-results) · [5. Team contributions](#5-team-contributions)

## 1. The problem

Natural language inference (NLI) asks how the meaning of one text relates to another. DiCo-NLI is a fine-grained, *directional* version of NLI for short phrases. Given an ordered pair of phrases (A, B), a system predicts one of four labels:

| Label | Meaning | Correct label for the reversed pair (B, A) |
|---|---|---|
| `EQUIVALENCE` | A and B mean the same thing | `EQUIVALENCE` |
| `FORWARD_ENTAILMENT` | A entails B, but not the other way | `BACKWARD_ENTAILMENT` |
| `BACKWARD_ENTAILMENT` | B entails A, but not the other way | `FORWARD_ENTAILMENT` |
| `NEGATIVE_OTHER` | Any other relation | (appears in one direction only) |

The order of the phrases matters. Every reversible pair appears in the data in both directions, so a good system must be correct *and* consistent: if it predicts `FORWARD_ENTAILMENT` for (A, B), it should predict `BACKWARD_ENTAILMENT` for (B, A). A standard classifier sees each direction separately and often breaks this rule.

**Metrics.** The official scorer reports three metrics, and we always report all three together:
- **Weighted F1:** item-level classification quality over the four labels.
- **SoftCons:** the share of reversible pairs whose two predictions are compatible under the reversal rule, whether or not they are correct.
- **HardCons:** the share of reversible pairs where both directions are predicted correctly.

**Data.** The phrases come from PhrasIS (image captions and news headlines). The task has four tracks (1 English, 2 Spanish, 3 Basque, 4 Mixed). We worked on **Track 1 (English)**:

| Split | Items | Label counts |
|---|---:|---|
| Train | 3,042 | FORWARD 881, BACKWARD 881, EQUIVALENCE 802, NEGATIVE_OTHER 478 |
| Development | 660 | FORWARD 190, BACKWARD 190, EQUIVALENCE 174, NEGATIVE_OTHER 106 (277 reversible pairs) |
| Test | hidden | released only in the official evaluation phase |

The splits are grouped by source pair, so the two directions of a pair never end up in different splits.

**Our approach in one line:** start from a DeBERTa model already trained on NLI, train it on both directions of every pair, and decode both directions together at prediction time so that they always agree.

## 2. Where the code is

The repository uses **one branch per model family**. `main` holds only the selected final model. The code, notebooks and results of every other experiment are on the other branches. Each branch has its own files, so open each branch to see them.

### How to open a branch

**On GitHub:** click the branch selector above the file list (it shows `main`), then pick a branch. You can also open a branch directly with a link of the form `https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/<branch>/<folder>`. Every branch below has its link.

**From the command line:**

```bash
git clone https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git
cd semeval-2027-task2-dico-nli
git branch -r                                    # list all branches
git checkout deberta-v3-base                     # switch to a branch (files on disk change)
git checkout main                                # come back
git show origin/modernbert:README.md             # read a file from another branch without switching
```

### Branch overview

| Branch | What it contains | Main folder | Read first |
|---|---|---|---|
| [`main`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/main) | Selected final model (DeBERTa-v3-base, NLI-pretrained, joint decoding) | repository root | this README |
| [`deberta-v3-base`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-base/experiments/deberta-v3-base) | All DeBERTa-v3-base experiments, in 3 folders | `experiments/deberta-v3-base/` | `gcp_vm/README.md`, `colab_pipeline/README.md`, `nli_rl/README.md` |
| [`modernbert`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/modernbert) | ModernBERT-base | repository root | `README.md`, `docs/findings.md` |
| [`roberta-base`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/roberta-base/experiments) | RoBERTa-base | `experiments/` | `experiments/roberta-base/README.md` |
| [`research/roberta-grouped-ablation`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/research/roberta-grouped-ablation/experiments) | RoBERTa-base: follow-up studies | `experiments/` | `experiments/roberta_research/README.md` |
| [`deberta-v3-large`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-large/experiments/deberta-v3-large) | DeBERTa-v3-large | `experiments/deberta-v3-large/` | `experiments/deberta-v3-large/README.md` |

The rest of this section lists, for each branch, what every important file does and where its results are.

---

### Branch `deberta-v3-base`: all DeBERTa-v3-base experiments

Everything is under `experiments/deberta-v3-base/`, in three independent folders.

#### 1. [`gcp_vm/`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-base/experiments/deberta-v3-base/gcp_vm): multi-seed runs on a GCP L4 GPU, and the source of `main`

```
gcp_vm/
├── README.md                                    overview of the GCP runs
├── notebooks/
│   ├── DiCoNLI_Track1_Reversal_DeBERTa_Colab.ipynb   reversal-aware NLI-pretrained DeBERTa (the final model; same as the notebook on `main`)
│   ├── build_track1_reversal_notebook.py             generates the notebook above
│   ├── SemEval_2027_DeBERTa_v3_Base_Two_Stage_CE_JS_GCP.ipynb            two-stage training: Stage 1 CE, Stage 2 CE + JS consistency
│   ├── SemEval_2027_DeBERTa_v3_Base_CE_Control_Fixed_Checkpoint_GCP.ipynb  matched control: same Stage 2 with λ = 0
│   └── GCP_CHANGES.md                                what was changed to run the Colab notebooks on GCP
├── scripts/
│   ├── run_track1_reversal.sh / run_track1_ablations.sh   run the final model and its ablations
│   ├── run_multiseed.sh, stage2_multiseed.py, summarize_multiseed.py   two-stage CE vs CE+JS over seeds 42–44
│   ├── deberta_seed_ensemble.py                           seed ensemble of the DeBERTa runs
│   ├── run_modernbert_multiseed.sh, modernbert_multiseed.py, modernbert_seed_ensemble.py, summarize_modernbert_multiseed.py
│   │                                                      ModernBERT re-runs over seeds 42–44
│   ├── paper_analysis.py                                  error analysis and significance tests (= main's error_analysis.py)
│   └── expand_predictions.py                              expands compact prediction files to CSV
└── results/
    ├── official_scores_all_runs.csv             official scores of every GCP run in one table (start here)
    ├── track1_base_nli_reversal/                final model (copied to main: results/final_model/)
    ├── track1_abl_lambda0/                      ablation: no consistency loss
    ├── track1_abl_plain_deberta/                ablation: no NLI pretraining
    ├── track1_large_nli_reversal/               same recipe with DeBERTa-v3-large
    ├── track1_paper_analysis/                   confusion matrices, per-class scores, error types
    ├── stage1_ce_only/, stage2_ce_js/, stage2_ce_only_control/   two-stage pipeline, seed 42
    ├── multiseed/                               two-stage CE vs CE+JS, seeds 42–44, with mean ± std
    └── modernbert_multiseed/                    ModernBERT λ = 0 vs λ = 0.5, seeds 42–44
```

#### 2. [`colab_pipeline/`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-base/experiments/deberta-v3-base/colab_pipeline): Colab pipeline with a held-out validation split

The model is selected and tuned on a validation split held out from train (15%, grouped by pair). The official dev set is used only as a test set.

```
colab_pipeline/
├── README.md                    how to run, and the results
├── train.py                     trains every experiment in its EXPERIMENTS dict; saves probabilities for both directions
├── analyze.py                   decoding (single / bidirectional / NEGATIVE_OTHER threshold), seed ensembles, result tables
├── dico_data.py                 data loading, held-out split, reverse pairing, official-scorer wrapper
├── requirements.txt
├── colab_runs/                  the two Colab notebooks that ran train.py (with outputs)
│   ├── 01_colab_base_and_stage2_ablation_seed42.ipynb
│   └── 02_colab_mnli_base_and_base_seeds.ipynb
├── notebooks/                   the original two-stage Colab notebooks (CE+JS, CE-only, fixed-checkpoint control)
├── runs/                        raw outputs of the 10 runs (config, history, probabilities, quick scores)
└── results/
    ├── results.md               all results in one readable table (start here)
    ├── all_results.csv, seed_summary.csv
    └── systems/<run>/<decoding>/scores.txt   official scorer output per run and decoding method
```

Experiments: plain vs NLI-pretrained DeBERTa-v3-base (3 seeds each), Stage 2 with and without the JS loss, with and without flipped NEGATIVE_OTHER pairs (2×2 study), NEGATIVE_OTHER threshold, and seed ensembles.

#### 3. [`nli_rl/`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-base/experiments/deberta-v3-base/nli_rl): NLI-pretrained DeBERTa + a reinforcement-learning stage

```
nli_rl/
├── README.md                                method and results
├── DiCo_NLI_track1_DeBERTa_NLI_RL.ipynb     full notebook: reversal-aware training, then a policy-gradient RL stage, joint decoding
└── results/                                 per-seed results, comparison table, classification report, run info
```

---

### Branch [`modernbert`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/modernbert): ModernBERT-base

```
README.md                  research question, methods, results table, observations
docs/
├── findings.md            main conclusions (start here)
├── experiment_log.md      every run in order
├── combined_loss.md       the CE + JS loss
├── bidirectional_inference.md   test-time averaging of both directions
└── provenance.md          where each reported number comes from
notebooks/
├── 01_modernbert_baseline.ipynb, 01b_baseline_early_stopping.ipynb     single-direction CE baseline
├── 02_reversal_aware_initial.ipynb, 02_reversal_aware_reproducible.ipynb   paired training with CE + JS (λ = 0.5)
├── 02b_combined_loss_bidirectional_inference.ipynb    CE + JS model with bidirectional inference
├── 03_baseline_bidirectional_inference.ipynb          baseline with bidirectional inference
├── 04_paired_ce_lambda_zero.ipynb, 04b_paired_ce_bidirectional.ipynb  paired CE control (λ = 0)
results/exp2_bidir/, exp3_bidir/, exp4_bidir/   official scores and predictions, single vs bidirectional
```

The multi-seed ModernBERT re-runs are in `deberta-v3-base` → `gcp_vm/results/modernbert_multiseed/`.

---

### Branch [`roberta-base`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/roberta-base/experiments): RoBERTa-base

```
experiments/
├── dico_NLI_roBERTa_base_ClassificationLoss.ipynb             baseline: CE classification loss
├── dico_NLI_roBERTa_base_ReversalTraining_KLDivergence.ipynb  reversal training with a KL consistency loss
├── dico_NLI_roBERTa_base_negativeClass_attentive.ipynb        NEGATIVE_OTHER-focused training
├── roberta-base/
│   ├── README.md                       design and commands (start here)
│   ├── train_dico_nli_roberta.py       standard and reversal (CE + MSE consistency) training
│   ├── export_roberta_probabilities.py exports class probabilities for ensembling
│   ├── metrics.py, tests/test_metrics.py   metric implementation and its tests
│   └── requirements.txt
└── roberta_kl/
    ├── README_KL_EXPERIMENT.md         symmetric-KL experiment
    ├── train_roberta_kl.py             paired training with symmetric KL (λ = 0 gives the CE control)
    ├── metrics.py, tests/test_loss.py
    └── requirements.txt
```

---

### Branch [`research/roberta-grouped-ablation`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/research/roberta-grouped-ablation/experiments): RoBERTa follow-up studies

This branch has the same `experiments/roberta-base/` folder as `roberta-base` (without the three notebooks), plus:

```
experiments/
├── roberta_kl/                         (extended) NEGATIVE_OTHER experiments
│   ├── COLAB_NEGATIVE_EXPERIMENTS.md   step-by-step Colab instructions (start here)
│   ├── negative_objectives.py, negative_threshold.py, hard_negative_augmentation.py   NEGATIVE_OTHER methods
│   ├── prepare_negative_splits.py, train_roberta_kl_baseline.py, predict_negative.py, official_outputs.py
│   ├── negative_error_analysis.py, compare_negative_runs.py
│   └── tests/test_negative_experiments.py
└── roberta_research/                   grouped ablation: CE vs CE + KL vs CE + KL + NEGATIVE_OTHER weighting
    ├── README.md                       how to reproduce (start here)
    ├── AUDIT.md                        audit of the study
    ├── experiment_comparison.csv       official scorer results
    ├── colab_study.ipynb               Colab notebook for the study
    ├── prepare.py, train.py, inference.py, score.sh, compare.py   split, train, predict, score, compare
    ├── calibrate.py, tune.py, refit.py      calibration, tuning, retraining the selected configuration
    ├── ensemble.py, stack.py                team ensemble and stacked meta-model
    ├── lexical.py, semantic.py, replay_semantic.py   diagnostics: lexical-overlap and frozen-MiniLM baselines
    └── tests/test_research.py
```

---

### Branch [`deberta-v3-large`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/deberta-v3-large/experiments/deberta-v3-large): DeBERTa-v3-large

```
experiments/deberta-v3-large/
├── README.md                  setup and commands
├── train_dico_nli_large.py    microsoft/deberta-v3-large: baseline and reversal-aware modes (--mode baseline | reversal | both)
├── requirements.txt
└── data/                      Track 1 train and dev CSVs
```

The NLI-pretrained DeBERTa-v3-large run that is compared with the final model is in `main` → `results/comparison/deberta_v3_large/`.

## 3. The best model (on the `main` branch)

**DeBERTa-v3-base (NLI-pretrained) + reversal-aware training + joint decoding, seed 42.**

We trained and compared four model families: DeBERTa-v3-base, DeBERTa-v3-large, RoBERTa-base and ModernBERT-base. Compared with the best model of every other family, it scored highest on all three official metrics (Section 4), so it is our selected system. All of its code and results are on this `main` branch, at the repository root. The other branches hold the experiments that led to it (Section 2).

### Method

1. **Backbone:** [`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli), a DeBERTa-v3-base already fine-tuned on MNLI, FEVER-NLI and ANLI. Its 3-label head is replaced with a new 4-label head, and the whole model is fine-tuned.
2. **Reversal-aware training:** every training pair is fed as (A, B) and as (B, A), with the reversed gold label for (B, A).
   Loss = cross-entropy for both directions + 1.0 × symmetric KL between p(·|A,B) and the label-reversed p(·|B,A).
3. **Training:** AdamW, lr 2e-5, weight decay 0.01, 16 pairs (32 inputs) per step, max length 64, up to 10 epochs with patience 3. An optional stage 2 (lr 5e-6, up to 6 epochs) is kept only if it improves the dev score. For seed 42, stage 1 (epoch 2) was kept.
4. **Joint decoding:** label = argmax over l of log p(l | A,B) + log p(rev(l) | B,A). This guarantees that the two directions of a pair are compatible.
5. **Selection:** for epochs and for the final seed, the highest mean of the three official scores (Weighted F1, SoftCons, HardCons) under joint decoding.
6. **No leakage:** the model only sees `text1` and `text2`. Instance IDs, `pair_id` and the links between the two directions of a pair are never used for training or prediction. The reversed input is built by swapping the two texts.
7. **External data:** public NLI data (MNLI, FEVER-NLI, ANLI), through the pretrained checkpoint only.

### Files on the `main` branch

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

### How to run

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

## 4. Final results

All scores come from the official scorer on the official development set, ×100.

**Evaluation note:** the test labels are hidden until the official evaluation phase, so all scores are on the official development set. Epochs and the final seed were selected on that same set, which makes these scores somewhat optimistic. They are reliable for comparing systems, but are not an unbiased estimate of test performance.

### Best model of each family

| Selected model | Weighted F1 | SoftCons | HardCons | Avg. |
|---|---:|---:|---:|---:|
| RoBERTa, JD* | 79.76 | 90.61 | 79.42 | 83.26 |
| **DeBERTa, NLI + JD (`main`)** | **84.62** | **96.75** | **90.25** | **90.54** |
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

## 5. Team contributions

Team 11.

| Member | Work | Branch(es) and folder(s) |
|---|---|---|
| Sreya Reddy | DeBERTa-v3-base: original two-stage notebooks, GCP multi-seed runs, the **selected final model** on `main`, its ablations and error analysis. ModernBERT experiments. | `main`; `deberta-v3-base` → `gcp_vm/`; `modernbert` |
| Vishva Bhupathi | RoBERTa-base experiments (classification loss, KL consistency, negative-class experiments, grouped ablation) and the DeBERTa-v3-large script | `roberta-base`; `research/roberta-grouped-ablation`; `deberta-v3-large` |
| Aravind | DeBERTa-v3-base: Colab pipeline with a held-out validation protocol (plain vs NLI-pretrained start, Stage 2 consistency-loss study, NEGATIVE_OTHER threshold, seed ensembles) and the NLI + reinforcement-learning notebook | `deberta-v3-base` → `colab_pipeline/` and `nli_rl/` |

## Acknowledgements

Task, data and official scorer: [SemEval 2027 Task 2 organizers](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI). Data is derived from PhrasIS.
