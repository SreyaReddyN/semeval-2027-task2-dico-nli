# SemEval 2027 Task 2 — DiCo-NLI: ModernBERT Research Experiments

**Status:** ModernBERT experiments recorded; DeBERTa work tracked separately.  
**Track:** English Track 1; directional natural language inference (NLI).  
**Important:** Scores below come from the **official development set**, not the hidden test set. They are single runs rather than confidence intervals. The original best baseline checkpoint is not available.

## Research question

Do paired supervision, reversal-consistency regularization, and bidirectional inference improve the correctness and reverse-pair consistency of four-way directional NLI?

Labels: `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER`.
Reversing the inputs swaps Forward ↔ Backward, while Equivalence and Negative/Other remain unchanged.

## Methods

1. **Baseline:** independent single-direction cross-entropy fine-tuning of `answerdotai/ModernBERT-base`.
2. **Reversal-aware training:** construct `(A,B)` and `(B,A)` pairs, minimizing the average of their cross-entropies plus Jensen–Shannon divergence between aligned prediction distributions, with `lambda=0.5`.
3. **Bidirectional inference:** average probabilities for `(A,B)` and reverse-aligned `(B,A)` predictions; no retraining.
4. **Paired CE control:** same paired data construction as reversal-aware training, but `lambda=0` (no JS contribution to gradients).

Full objective:

```text
L = 0.5 * (CE(A,B) + CE(B,A)) + lambda * JS(p_AB, align_reverse(p_BA))
```

**Sampling caveat:** paired construction does not preserve the original per-row class distribution. Comparisons between the baseline and paired experiments are therefore not a clean isolation of the consistency objective. The paired `lambda=0` versus `lambda=0.5` ablation addresses this more directly but still has single-seed uncertainty.

## Official development results

| Configuration | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| Original baseline (unreproduced checkpoint) | **0.7976** | 0.8484 | 0.8014 |
| Retrained baseline, standard inference | 0.7189 | 0.7798 | 0.7004 |
| Retrained baseline + bidirectional | 0.7153 | **0.9097** | 0.7581 |
| Paired CE + JS (`lambda=0.5`), standard inference | 0.7811 | 0.8087 | 0.7509 |
| Paired CE + JS (`lambda=0.5`) + bidirectional | 0.7949 | 0.8881 | **0.8087** |
| Paired CE (`lambda=0`), standard inference | 0.7919 | 0.7978 | 0.7401 |
| Paired CE (`lambda=0`) + bidirectional | 0.7967 | 0.8520 | 0.7870 |

Where the corresponding result ZIPs were available, scores were taken directly from their official `scores.txt` files under `results/`. The original baseline metrics were recorded during earlier notebook runs, but its original trained checkpoint is missing; they must not be presented as reproduced here.

## Main observations

- Bidirectional inference improved **all three** metrics for the two paired-training models.
- With bidirectional inference held fixed, `lambda=0.5` achieved higher SoftCons and HardCons than `lambda=0`, but slightly lower Weighted F1 (0.7949 vs 0.7967).
- The best development **HardCons** came from paired CE + JS + bidirectional inference.
- Highest SoftCons overall came from applying bidirectional inference to the retrained baseline, but its Weighted F1 was substantially lower.
- These observations are **associational for the recorded runs**, not evidence of robust performance across seeds or unseen test examples.

## Repository map

```text
notebooks/         Clean, output-free experiment notebooks
results/           Verified official dev scorer text/JSON and prediction CSVs
  exp2_bidir/      Paired CE + JS, single vs. bidirectional
  exp3_bidir/      Retrained baseline, single vs. bidirectional
  exp4_bidir/      Paired CE only, single vs. bidirectional
docs/              Study setup, findings, provenance, next steps
requirements.txt   Reproducibility starting point
```

## Reproduce

1. Open a notebook in Google Colab with an NVIDIA GPU and run cells in order.
2. Each notebook obtains the SemEval data from [the task organizers' repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI). Follow the organizers' data-license and participation terms.
3. Use each notebook's separate output directory; do not overwrite earlier checkpoints.
4. Evaluate using the official `evaluation_functions` module, supplying the official dev reference and your `instance_id,label` predictions CSV.
5. Compare **the same checkpoint** for single vs. bidirectional inference. For the `lambda` ablation, maintain matched training data construction, seed, and configuration.

## Research integrity and publishing

- This Git history was **assembled from already-completed work at the time of repository preparation**, not backdated to pretend the code was committed during earlier experiments.
- The original Colab execution logs are not included in this public-ready snapshot; clean notebooks contain source code only.
- **Before making the repo public**, verify the SemEval task's publication rules. Keep licensed datasets, private credentials and checkpoints out of Git.
- For continued research: make each meaningful code, evaluation or documentation change in a new dated commit, rather than artificial daily commits.

See [docs/experiment_log.md](docs/experiment_log.md), [docs/findings.md](docs/findings.md), and [docs/provenance.md](docs/provenance.md).
