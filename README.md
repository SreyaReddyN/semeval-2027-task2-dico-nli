# semeval-2027-task2-dico-nli
SemEval 2027 Task 2: Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)

## DeBERTa-v3-base (branch `deberta-v3-base`)

Code, saved runs and results are in [`experiments/deberta-v3-base/colab_pipeline/`](experiments/deberta-v3-base/colab_pipeline/). Its own README explains how to run it. The GCP VM runs of the original two-stage protocol are in `experiments/deberta-v3-base/gcp_vm/`, and the NLI-backbone + RL notebook is in `experiments/deberta-v3-base/nli_rl/`.

**Track:** English Track 1. **Protocol:** each run holds out 15% of train (grouped by source pair) for checkpoint selection and for tuning the NEGATIVE_OTHER threshold. The official dev set is never used for any choice, so it serves as our test set. All scores come from the official scorer.

**Models:** `base` is `microsoft/deberta-v3-base`. `mnli_base` is `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, the same architecture already fine-tuned on NLI data. Three seeds each (42, 1, 2).

| Configuration (official dev) | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| `base`, standard inference (3-seed mean) | 0.8211 | 0.8797 | 0.8291 |
| `base` + bidirectional (3-seed mean) | 0.8154 | 0.9133 | 0.8448 |
| `mnli_base`, standard inference (3-seed mean) | 0.8282 | 0.8676 | 0.8291 |
| `mnli_base` + bidirectional (3-seed mean) | 0.8365 | 0.9170 | 0.8616 |
| `mnli_base` + bidirectional, 3-seed probability average | **0.8538** | 0.9206 | 0.8773 |
| `mnli_base` + bidirectional + NEGATIVE_OTHER threshold, 3-seed average | 0.8297 | **0.9495** | **0.8953** |

Stage 2 paired training (with and without the JS term, with and without synthetic flipped NEGATIVE_OTHER copies) did not beat plain Stage 1 training on dev; these runs use one seed, so differences are within noise. The NEGATIVE_OTHER threshold raises SoftCons and HardCons but lowers Weighted F1.

Full tables: [`results/results.md`](experiments/deberta-v3-base/colab_pipeline/results/results.md). Per-run probabilities, histories and configs: [`runs/`](experiments/deberta-v3-base/colab_pipeline/runs/).
