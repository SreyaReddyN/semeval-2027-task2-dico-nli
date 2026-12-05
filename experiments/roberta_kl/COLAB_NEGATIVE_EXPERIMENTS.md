# Colab experiments for NEGATIVE_OTHER

The archived 0.7976 and 0.7922 KL figures require the corresponding checkpoint and an official replay before comparison. The locally replayed frozen-NLI result was 0.7681 Weighted F1. Its negative precision, recall and F1 were 0.667, 0.453 and 0.539. Negative F1 was the lowest of its four classes. The organizer scorer counted 58 negative false negatives and 24 negative false positives. This evidence applies to that frozen model. Establish the equivalent baseline diagnostics for the KL checkpoint with the replay and analysis commands below.

Each code block is a Colab Python cell. The local preflight used the same Track 1 release and found 13 overlapping training rows to exclude. The resulting fit split had 1,813 rows, with 606 rows for checkpoint selection and 610 for calibration. Set the runtime to GPU. The commands keep the original Drive datasets and checkpoints intact. Every run uses a fresh timestamped directory under `roberta_results`. Keep all experiment settings identical except the named ablation.

## 1. Mount Drive and get the code

```python
from google.colab import drive
drive.mount('/content/drive')

from pathlib import Path
from datetime import datetime, timezone

ROOT = '/content/semeval-2027-task2-dico-nli'
E = f'{ROOT}/experiments/roberta_kl'
ORG = '/content/dico-organizer'
BRANCH = 'research/roberta-grouped-ablation'
PROJECT = '/content/drive/MyDrive/DiCo_NLI_Project'
DATA = '/content/dico-negative-data'
RUN = f'{PROJECT}/roberta_results/negative_{datetime.now(timezone.utc):%Y%m%d_%H%M%S_%f}'
Path(DATA).mkdir(exist_ok=True)
Path(RUN).mkdir(parents=True)
```

Use the Git cell when the research branch is published. For a local-only revision, use the source ZIP cell instead.

```python
if Path(ROOT, '.git').is_dir():
    !git -C "{ROOT}" fetch origin "{BRANCH}"
    !git -C "{ROOT}" switch "{BRANCH}"
    !git -C "{ROOT}" merge --ff-only FETCH_HEAD
else:
    !git clone --branch "{BRANCH}" https://github.com/SreyaReddyN/semeval-2027-task2-dico-nli.git "{ROOT}"
```

```python
from google.colab import files
from zipfile import ZipFile

assert not Path(ROOT).exists(), 'Use a fresh runtime or a distinct extraction directory'
uploaded = files.upload()  # Select the source ZIP supplied with this guide.
assert len(uploaded) == 1
with ZipFile(next(iter(uploaded))) as archive:
    archive.extractall(ROOT)
```

## 2. Install, validate and create isolated splits

```python
%cd {E}
!python -m pip install -q -r requirements.txt
!nvidia-smi
import torch
assert torch.cuda.is_available(), 'Select a GPU runtime in Colab'

if not Path(ORG, '.git').is_dir():
    !git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git "{ORG}"
!git -C "{ORG}" checkout --detach 2c3e909bfa263a583976d30e2f3fcfc43fedff20

!cp "{PROJECT}/datasets/train_preprocessed.csv" "{DATA}/train.csv"
!cp "{PROJECT}/datasets/dev_preprocessed.csv" "{DATA}/dev.csv"
TRAIN_REF = f'{ORG}/final_data/train/dico_nli_train_track1_reference.csv'
DEV_REF = f'{ORG}/final_data/dev/dico_nli_dev_track1_reference.csv'
SPLIT = f'{RUN}/split'
!DICO_ORGANIZER="{ORG}" python -m pytest -q tests
!python prepare_negative_splits.py "{DATA}/train.csv" "{DATA}/dev.csv" "{TRAIN_REF}" "{DEV_REF}" "{SPLIT}" --seed 42
!python train_roberta_kl.py --train-csv "{SPLIT}/fit.csv" --dev-csv "{SPLIT}/validation.csv" --organizer "{ORG}" --dev-reference "{SPLIT}/validation.csv" --validate-only
```

The split compares IDs, labels, pair IDs and texts against the pinned organizer release. It excludes full training groups whose normalized text pairs overlap official dev, then assigns approximately 60% to fitting, 20% to checkpoint selection, and 20% to threshold calibration. Both directions and normalized text duplicates stay together. Every ablation uses the same fitting and selection splits. The organizer scorer chooses the first epoch exceeding the previous best by `--min-delta`. Here `--min-delta 0` selects the highest observed Weighted F1, keeping the earlier epoch on ties. The trainer can resume into the same output directory with the original arguments and `--resume`.

## 3. Generate and review candidates

```python
!python hard_negative_augmentation.py generate "{SPLIT}/fit.csv" "{RUN}/candidates_for_review.csv" --seed 42
```

Copy the review CSV to `reviewed_candidates.csv` in the same run directory. Review both directions of each candidate, including quantifier scope, negation scope and entity identity. Fill `review_label` with one of the four task labels or `REJECT`, and fill `reviewer` for each approved negative. Preserve the text, candidate ID, transformation and source fields. Generated edits and high lexical overlap do not determine the final label. Candidate generation reads only the fit split. Exact normalized matches to existing pairs and high token-overlap near-duplicates among negative pairs are screened out. The selected sizes are targets and require that many approved candidates after filtering. The materializer fails with the available count when a target cannot be met.

```python
REVIEW = f'{RUN}/reviewed_candidates.csv'
assert Path(REVIEW).is_file()
!python hard_negative_augmentation.py materialize "{SPLIT}/fit.csv" "{SPLIT}/hardneg_100.csv" --review "{REVIEW}" --count 100 --seed 42
!python hard_negative_augmentation.py materialize "{SPLIT}/fit.csv" "{SPLIT}/hardneg_250.csv" --review "{REVIEW}" --count 250 --seed 42
# Optional 500-example arm, after at least 500 candidates pass review and deduplication.
# !python hard_negative_augmentation.py materialize "{SPLIT}/fit.csv" "{SPLIT}/hardneg_500.csv" --review "{REVIEW}" --count 500 --seed 42
```

For hard-example mining, supply canonical out-of-fold probabilities from models whose fitting folds excluded the scored source groups. This ranks training negatives by low gold-class confidence. Fold provenance must be verified when producing those probabilities. Development predictions cannot pass the fitting-ID check.

```python
# Set this only after generating grouped out-of-fold probabilities on fit.csv.
OOF = f'{RUN}/fit_oof_probabilities.csv'
if Path(OOF).is_file():
    !python hard_negative_augmentation.py mine "{SPLIT}/fit.csv" "{RUN}/hard_training_negatives.csv" --oof-probabilities "{OOF}"
```

## 4. Run the isolated ablations

Run each line separately to control the Colab budget. Treat E0 as the matched baseline. The preserved `train_roberta_kl_baseline.py` is the original implementation for replaying historical settings. Use the updated trainer and organizer scorer for a fair comparison.

```python
COMMON = f'--device cuda --dev-csv "{SPLIT}/validation.csv" --dev-reference "{SPLIT}/validation.csv" --organizer "{ORG}" --seed 42 --epochs 12 --patience 3 --min-delta 0 --batch-size 1 --grad-accum 4 --eval-batch-size 2 --kl-weight 0.1 --negative-weight 1.0'
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/fit.csv" --output-dir "{RUN}/kl_baseline"
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/hardneg_100.csv" --output-dir "{RUN}/kl_hardneg_100"
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/hardneg_250.csv" --output-dir "{RUN}/kl_hardneg_250"
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/fit.csv" --classifier-type hierarchical --hierarchical-weight 1.0 --output-dir "{RUN}/kl_hierarchical"
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/fit.csv" --focal-gamma 2 --output-dir "{RUN}/kl_focal"
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/fit.csv" --label-smoothing 0.1 --output-dir "{RUN}/kl_label_smoothing"
# Optional once hardneg_500.csv exists.
# !python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/hardneg_500.csv" --output-dir "{RUN}/kl_hardneg_500"
```

E6 combines the augmentation size selected on internal validation with the hierarchical head. The example uses 100. Reuse the same seed, comparator and T4 memory settings. Add `--gradient-checkpointing` to every arm if required for memory. The resumable optimizer state is larger than the exported best checkpoint, so check Drive free space before starting multiple runs.

```python
BEST_AUG = 100
!python train_roberta_kl.py {COMMON} --train-csv "{SPLIT}/hardneg_{BEST_AUG}.csv" --classifier-type hierarchical --hierarchical-weight 1.0 --output-dir "{RUN}/kl_hardneg_hierarchical"
!python compare_negative_runs.py "{RUN}/validation_comparison.csv" "{RUN}"/kl_*
```

The hierarchical output uses `P(reversible) × P(relation | reversible)` for the first three labels and `P(negative)` for the fourth. The gate trains on both directions and negative singletons. Conditional CE trains only on reversible rows. Pair-unit weighting and the reversal KL use the same ordering as the baseline. Supervised contrastive learning and additional attention are unavailable in this implementation.

## 5. Replay a saved checkpoint and optionally calibrate

Select the run from the internal validation table. For a historical checkpoint, point `CHECKPOINT` to its existing `best_model` directory and compare its emitted predictions and official scores against the corresponding saved predictions. Use the original maximum length if the historical config omitted it. The prediction command reads IDs and texts and works on unlabeled input.

```python
ARM = 'kl_baseline'  # Replace using the internal comparison.
CHECKPOINT = f'{RUN}/{ARM}/best_model'
!python predict_negative.py "{CHECKPOINT}" "{DATA}/dev.csv" "{RUN}/dev_replay" --device cuda
!python negative_error_analysis.py "{DEV_REF}" "{RUN}/dev_replay/predictions.csv" "{ORG}" "{RUN}/dev_analysis" --probabilities "{RUN}/dev_replay/probabilities.csv" --linguistic
```

If an original official-format prediction file is available, repeat the analysis with `--compare /path/to/official_predictions.csv`. Confidence comes from the probability assigned to the reported class. The linguistic columns are string-based proxies, including capitalized-token differences as a rough entity signal.

E7 selects the threshold using the calibration partition only. If its grid does not improve calibration Weighted F1 over argmax, the saved decision uses argmax. Apply the saved threshold to development or test predictions without reading gold labels. The original four-class probabilities are retained alongside the thresholded labels.

```python
!python predict_negative.py "{CHECKPOINT}" "{SPLIT}/calibration.csv" "{RUN}/calibration_predictions" --device cuda
!python negative_threshold.py fit "{SPLIT}/calibration.csv" "{RUN}/calibration_predictions/probabilities.csv" "{RUN}/negative_threshold.json" --protect "{SPLIT}/fit.csv" --protect "{SPLIT}/validation.csv" --protect "{DATA}/dev.csv"
!python negative_threshold.py apply "{DATA}/dev.csv" "{RUN}/dev_replay/probabilities.csv" "{RUN}/dev_thresholded" --threshold-file "{RUN}/negative_threshold.json"
!python negative_error_analysis.py "{DEV_REF}" "{RUN}/dev_thresholded/predictions.csv" "{ORG}" "{RUN}/dev_thresholded_analysis" --probabilities "{RUN}/dev_thresholded/probabilities.csv" --compare "{RUN}/dev_replay/predictions.csv" --linguistic
!python compare_negative_runs.py "{RUN}/official_dev_comparison.csv" "{RUN}/dev_analysis" "{RUN}/dev_thresholded_analysis"
```

Use the same checkpoint to produce calibration and evaluation probabilities. Keep the validation and official-development tables separate. The default direct trainer invocation without organizer arguments supports legacy local scoring. Every training command in this guide uses the pinned organizer implementation.
