# RoBERTa-base — DiCo-NLI (SemEval-2027 Task 2)

RoBERTa experiments for English Track 1 of **Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)**. The implementation compares standard classification, reversal-aware training, consistency regularization and negative-class weighting using `FacebookAI/roberta-base` (approximately 125M parameters).


## Experiments

| Configuration | Training objective |
|---|---|
| Classification | Standard cross-entropy (CE) on ordered examples |
| Combined loss (MSE) | Paired CE plus mean squared error between aligned probability distributions |
| Paired classification control | Grouped CE without explicit consistency regularization |
| Combined loss (JD) | Grouped CE plus half-Jeffreys divergence (symmetric KL) |
| JD + negative weighting | Same JD objective with negative-class CE weight increased to 1.5 |

For paired positive examples, the classification objective averages CE for both input orders. The combined objective adds a consistency penalty weighted by lambda. The reverse distribution is aligned using the permutation `[0, 2, 1, 3]` in canonical class order. JD is implemented as `0.5 * (KL(p || q) + KL(q || p))`, where `q` denotes the aligned reverse distribution. JD and Jensen–Shannon divergence are different objectives. In the original MSE trainer, singleton negative examples are dynamically reversed; in the grouped JD trainer, negative singletons receive one classification loss and no consistency penalty.

## Repository layout

This README describes the `roberta-base` branch. Paths below are relative to the repository root.

```text
experiments/
├── dico_NLI_roBERTa_base_ClassificationLoss.ipynb
├── dico_NLI_roBERTa_base_ReversalTraining_KLDivergence.ipynb
├── dico_NLI_roBERTa_base_negativeClass_attentive.ipynb
├── roberta-base/
│   ├── train_dico_nli_roberta.py
│   ├── export_roberta_probabilities.py
│   ├── metrics.py
│   ├── requirements.txt
│   └── tests/test_metrics.py
└── roberta_kl/
    ├── train_roberta_kl.py
    ├── metrics.py
    ├── requirements.txt
    ├── README_KL_EXPERIMENT.md
    └── tests/test_loss.py
```

Additional grouped ablations, scorer audits, joint decoding and negative-class diagnostics are available on the [`research/roberta-grouped-ablation`](https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli/tree/research/roberta-grouped-ablation) branch under `experiments/roberta_research/`.

## Installation and data preparation

Use Python 3.10+ and a CUDA GPU (recommended), Apple MPS, or CPU. The dependency files specify PyTorch, Hugging Face Transformers, pandas, NumPy, scikit-learn, tqdm, safetensors and pytest.

```bash
git clone --branch roberta-base https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git
cd semeval-2027-task2-dico-nli
python -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/roberta-base/requirements.txt
```

Obtain the English Track 1 training and labeled development CSVs from the organizers. Set absolute paths to the local files (the example filenames below follow the original trainer's defaults). Use files with the required instance IDs, pair IDs, texts and labels.

```bash
export TRAIN=/absolute/path/dico_nli_train_track1_participant_labeled.csv
export DEV=/absolute/path/dico_nli_dev_track1_participant_labeled.csv
export OUT="$PWD/outputs/roberta"
mkdir -p "$OUT"
```

For Colab, select a GPU runtime and set `OUT` to a persistent Google Drive directory after mounting Drive. Do not commit datasets unless redistribution is permitted.

## Training and reproduction

### 1. Classification and combined MSE

Run from the repository root. Both modes initialize independent models; the reversal run is not a continuation of the standard checkpoint.

```bash
python experiments/roberta-base/train_dico_nli_roberta.py \
  --mode validate --train-csv "$TRAIN" --dev-csv "$DEV"

python experiments/roberta-base/train_dico_nli_roberta.py \
  --mode standard --train-csv "$TRAIN" --dev-csv "$DEV" \
  --device cuda --seed 42 --epochs 10 --batch-size 1 \
  --grad-accum 4 --eval-batch-size 2 --patience 2 \
  --output-dir "$OUT/classification_mse"

python experiments/roberta-base/train_dico_nli_roberta.py \
  --mode reversal --train-csv "$TRAIN" --dev-csv "$DEV" \
  --device cuda --seed 42 --epochs 10 --reverse-batch-size 1 \
  --grad-accum 4 --eval-batch-size 2 --consistency-weight 0.5 \
  --patience 2 --output-dir "$OUT/classification_mse"
```

### 2. Grouped JD experiments

The grouped trainer supports a matched paired-classification control, JD regularization and JD with negative weighting. Run each configuration in a separate directory.

```bash
python experiments/roberta_kl/train_roberta_kl.py \
  --validate-only --train-csv "$TRAIN" --dev-csv "$DEV"

for arm in paired_ce jd jd_negative; do
  case "$arm" in
    paired_ce) KL=0; NEG=1.0 ;;
    jd) KL=0.1; NEG=1.0 ;;
    jd_negative) KL=0.1; NEG=1.5 ;;
  esac
  python experiments/roberta_kl/train_roberta_kl.py \
    --train-csv "$TRAIN" --dev-csv "$DEV" --device cuda \
    --seed 42 --epochs 12 --patience 3 --kl-weight "$KL" \
    --negative-weight "$NEG" --output-dir "$OUT/$arm"
done
```

Use `--device mps` on supported Apple hardware; `--gradient-checkpointing` can reduce activation-memory requirements. Resume an interrupted run using the same configuration and `--resume` when a trusted epoch-boundary checkpoint exists. The commands above reproduce the documented configurations, not guaranteed historical scores.

### Training settings

| Parameter | Classification / MSE | Grouped CE / JD |
|---|---|---|
| Learning rate | 2e-5 | 1e-5 |
| Maximum epochs | 10 | 12 |
| Early stopping patience | 2 | 3 |
| Maximum sequence length | 128 | 128 |
| Microbatch size | 1 item or pair | 1 pair group |
| Gradient accumulation | 4 | 4 |
| Evaluation batch size | 2 | 2 |
| Consistency coefficient | 0 / 0.5 | 0 / 0.1 |
| Negative weight | — | 1.0 / 1.5 |
| Seed in example commands | 42 | 42 |
| Checkpoint selection | Dev weighted F1 | Dev weighted F1 |

The grouped trainer uses AdamW, weight decay 0.05, classifier dropout 0.20 and linear warmup/decay (warmup ratio 0.1). Historical configurations differ in optimization and pairing, so comparisons across trainer families do not isolate the loss alone.

## Evaluation and results

- **Weighted F1:** support-weighted classification F1 across all four labels.
- **SoftCons:** proportion of eligible gold-positive reversal pairs with compatible positive predictions under the official reversal rule.
- **HardCons:** proportion of eligible reversal pairs with both predictions correct.
- **Average:** arithmetic mean of the three metrics; a team-defined selection criterion, not classification accuracy or an official ranking formula.

### Historical development results

Scores are percentages. These are historical reported results used in the manuscript, not independently reproduced checkpoint scores.

| Experiment | Weighted F1 | SoftCons | HardCons | Average |
|---|---:|---:|---:|---:|
| Classification | 76.59 | 91.34 | 76.17 | 81.37 |
| Combined loss (MSE) | 74.81 | 90.61 | 72.20 | 79.21 |
| **Combined loss (JD)** | **79.76** | **90.61** | **79.42** | **83.26** |
| JD + negative weighting | 79.22 | 88.81 | 77.62 | 81.88 |

Combined JD has the highest historical composite. Selection remains **provisional** because its original checkpoint is unavailable in the audited archive. Increased negative weighting did not improve the historical composite. These results do not establish that JD alone caused the improvement.

### Official-scorer audit

The research branch re-evaluated archived predictions using the organizer scorer pinned to commit `2c3e909bfa263a583976d30e2f3fcfc43fedff20`.

| Archived predictions | Weighted F1 | SoftCons | HardCons | Average |
|---|---:|---:|---:|---:|
| **Classification** | **76.59** | **83.75** | **76.17** | **78.84** |
| Combined loss (MSE) | 74.81 | 80.51 | 72.20 | 75.84 |

The historical local metric counted negative/negative predictions on eligible positive pairs as consistent; the official scorer does not. Fresh inference from the available standard checkpoint also failed to reproduce its archived prediction scores. No official replay of the missing historical best JD checkpoint is claimed. See `experiments/roberta_research/AUDIT.md` and `experiment_comparison.csv` on the research branch for details.

### Official scoring

After installing the organizer's evaluation module according to its instructions, score each run's exported `official_predictions.csv` against the official reference CSV:

```bash
python -m evaluation_functions \
  --gold /absolute/path/dico_nli_dev_track1_reference.csv \
  --predictions "$OUT/classification_mse/standard/official_predictions.csv" \
  --output-dir "$OUT/official_standard_score"
```

The submission CSV contains `instance_id,label` only. For the pinned organizer checkout, the research branch also provides `score.sh`; follow its README for the corresponding scorer invocation.

## Output artifacts and tests

The trainers save epoch histories, best checkpoints, prediction CSVs, metrics and classification diagnostics. Typical files include `epoch_metrics_df.csv`, `results_df.csv`, `best_model/`, `last_checkpoint/state.pt` and `official_predictions.csv`. The baseline trainer also saves detailed predictions, classification reports, confusion matrices and pair errors.

Run the two test suites separately because both directories contain a module named `metrics`:

```bash
python -m pytest -q experiments/roberta-base/tests
python -m pytest -q experiments/roberta_kl/tests
```

Keep model weights, optimizer states, private data and credentials out of Git. Retain lightweight configurations, metrics, predictions where permitted, and logs needed to reproduce reported results.

## Limitations and next steps

Historical runs used official development data for checkpoint selection, so reported scores are development estimates rather than independent test performance. The grouped research pipeline separates fitting and model selection, screens normalized text overlaps, and supports independent and joint decoding. Further work should regenerate the missing JD checkpoint, verify label mappings, score all final predictions using the same official scorer and repeat matched ablations across seeds. Negative-class recognition remains a particular concern.

The RoBERTa investigation is part of the team's broader comparison with DeBERTa and ModernBERT. The final cross-architecture candidate is selected separately; the RoBERTa historical winner is not the overall project winner.
