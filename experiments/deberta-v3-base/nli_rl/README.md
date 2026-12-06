# NLI-pretrained DeBERTa-v3-base + reversal-aware training + RL (Track 1, English)

SemEval-2027 Task 2 (DiCo-NLI), track 1 English. Labels: EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER.

## Method
- **Backbone:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (DeBERTa-v3-base already fine-tuned on NLI). Its 3-label head is replaced by a new 4-label head, and the whole model is fine-tuned.
- **Supervised stage (reversal-aware):** each pair is fed as A→B and B→A. Loss = cross-entropy in both directions (B→A against the reversed label) + 1.0 × symmetric KL between the two directions. AdamW, lr 2e-5, weight decay 0.01, 1 epoch warmup then linear decay, 16 pairs per step, max length 64, up to 10 epochs, early stopping with patience 3.
- **RL stage:** policy gradient on the exact expected reward over all 16 label pairs. Reward = 1.0 × accuracy + 1.0 × both directions correct + 0.5 × mirrored labels, plus 0.05 × KL to the supervised model and 0.5 × cross-entropy. lr 5e-6, up to 6 epochs, patience 3. Kept only if it beats the supervised model on dev.
- **Joint decoding:** label = argmax over l of log p(l | A,B) + log p(rev(l) | B,A). Instance IDs are never used.
- **Epoch selection:** the mean of W-F1, SoftCons and HardCons on dev.
- **Chosen model:** seed 42 after the RL stage. Seeds 43 and 44 and an ensemble of the three are reported for comparison.
- **External data:** MNLI, FEVER-NLI and ANLI, through the backbone checkpoint.

## Results (track1 dev, official scorer, joint decoding, ×100)

| System | W-F1 | SoftCons | HardCons |
|---|---|---|---|
| Pilot baseline (organizers) | 75.00 | 84.00 | 79.00 |
| Earlier best: two-stage CE + JS (plain deberta-v3-base) | 82.49 | 87.36 | 83.03 |
| Supervised, mean of 3 seeds | 85.03 | 92.30 | 86.88 |
| + RL, mean of 3 seeds | 85.32 | 91.82 | 87.12 |
| Ensemble of 3 (probability average, no bias) | 85.39 | 90.97 | 87.00 |
| **Chosen model: seed 42 after RL** | **86.80** | **92.06** | **88.45** |

Per-label F1 of the chosen model: EQUIVALENCE 86.5, FORWARD 91.9, BACKWARD 91.2, NEGATIVE_OTHER 70.1.

**Notes**
- The epochs and the chosen seed were picked on dev, so these scores are slightly optimistic. Seeds differ by about ±1.5 points, so expect new data to land nearer the 3-seed mean.
- RL changed only seed 42. On seeds 43 and 44 it kept the supervised model, so RL gives no reliable gain.
- NEGATIVE_OTHER is the weakest label.

## Files
| File | What it is |
|---|---|
| `DiCo_NLI_track1_DeBERTa_NLI_RL.ipynb` | The notebook: training, scoring, report, optional train + dev model for the test submission |
| `results/per_seed_results.csv` | Every seed, before and after RL, single and joint decoding |
| `results/comparison.csv` | Against the earlier notebooks and the baseline |
| `results/classification_report_seed42.txt` | Per-label precision, recall, F1 and the confusion matrix of the chosen model |
| `results/run_info.json` | Configuration, best epochs, external data, library versions |

The result files were transcribed from the printed output of the Colab run on 2026-12-05 (scores rounded to 4 decimals). Running the notebook writes them directly, together with `curves.png` and the per-epoch `history_seed*_*.csv` files.

## How to run
1. Open the notebook in Google Colab and choose `Runtime → Change runtime type → T4 GPU`.
2. `Runtime → Run all` (about 20–25 minutes). The notebook downloads the official data and scorer from the task repository.
3. The results are zipped and downloaded at the end. The chosen model's weights are saved to `/content/models/seed42_rl`. Set `SAVE_MODELS_TO_DRIVE = True` in section 10 to copy them to Google Drive. They are not stored in this repository (about 0.7 GB).
4. For the test submission, set `TRAIN_FOR_SUBMISSION = True` in section 11 and call `write_submission(...)` on the test file once it's released.
