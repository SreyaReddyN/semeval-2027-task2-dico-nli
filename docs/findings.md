# Findings and next questions

## What the controlled runs show

At matched paired-training settings, a JS weight of `lambda=0.5` improved directional consistency relative to `lambda=0`, with a modest decrease in classification Weighted F1.

### Normal inference

| Metric | Paired CE, lambda=0 | Paired CE + JS, lambda=0.5 |
|---|---:|---:|
| Weighted F1 | 0.791870883747 | 0.781081454920 |
| SoftCons | 0.797833935018 | 0.808664259928 |
| HardCons | 0.740072202166 | 0.750902527076 |

### Bidirectional inference

| Metric | Paired CE, lambda=0 | Paired CE + JS, lambda=0.5 |
|---|---:|---:|
| Weighted F1 | 0.796749216074 | 0.794898910421 |
| SoftCons | 0.851985559567 | 0.888086642599 |
| HardCons | 0.787003610108 | 0.808664259928 |

In the bidirectional comparison, using JS improved SoftCons by about 3.61 percentage points and HardCons by 2.17 points, but reduced F1 by about 0.19 points. These are dev-set comparisons from a single run per configuration.

## Limitations

- No test-set claim is justified from development data.
- No multi-seed uncertainty estimate is yet available.
- The first original baseline checkpoint is missing; its unusually strong results should be treated with care.
- Pair construction shifts effective class sampling; paired-vs-baseline comparisons are confounded.
- Checkpoint selection used development Weighted F1; observed performance may reflect selection on this set.

## Future work

1. Train at least three matched seeds for each lambda setting, then report mean and standard deviation.
2. Compare error patterns by label and reverse-pair category.
3. Test intermediate `lambda=0.1` **only with a clearly defined selection protocol**.
4. Evaluate a different encoder backbone (e.g. DeBERTa-v3-large) without making unsupported cross-architecture causal claims.
5. Document test-set results only when official evaluation becomes available and disclosure is permitted.
