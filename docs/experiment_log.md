# ModernBERT experiment log

The commits in this curated repository were made when it was assembled, not on each experiment's original execution date.

## Baseline

- Model: `answerdotai/ModernBERT-base`, approximately 149.6M parameters with classification head.
- Standard classification-only training with a four-label classifier.
- First baseline: recorded official dev Weighted F1 0.797633271, SoftCons 0.848375451264, HardCons 0.801444043321. Original checkpoint not retained.
- Retrained baseline: Weighted F1 0.718947705806, SoftCons 0.779783393502, HardCons 0.700361010830. Best epoch 4, stopped after epoch 7. Large variation from first baseline requires further reproducibility checks.

## Experimental design caveat

The paired method groups previously included reversed rows as one item and synthesizes missing reversals. This shifts effective example sampling/class balance. Therefore comparisons between baseline and paired training conflate multiple changes. The `lambda=0` control is essential.

## Reversal-aware combined loss, Experiment 2

- Initial run: Weighted F1 0.790290093648, SoftCons 0.790613718412, HardCons 0.754512635379.
- Reproducible rerun (saved checkpoint): Weighted F1 0.781081454920, SoftCons 0.808664259928, HardCons 0.750902527076.
- Paired dataset: 1,283 matched reversals + 476 synthesized = 1,759 two-direction items.
- Objective: mean CE in both directions plus `0.5 * JS` of reverse-aligned probability distributions.

## Bidirectional inference

- Retrained baseline: F1 0.718947705806 → 0.715311630898; SoftCons 0.779783393502 → 0.909747292419; HardCons 0.700361010830 → 0.758122743682.
- Paired CE + JS: F1 0.781081454920 → 0.794898910421; SoftCons 0.808664259928 → 0.888086642599; HardCons 0.750902527076 → 0.808664259928.

## Matched paired CE control, Experiment 4

- Same paired data-construction method as Experiment 2, but `lambda=0`; full model fine-tuning.
- Saved best control: epoch 4; early stopping at epoch 7.
- Standard inference: Weighted F1 0.791870883747, SoftCons 0.797833935018, HardCons 0.740072202166.
- Bidirectional: Weighted F1 0.796749216074, SoftCons 0.851985559567, HardCons 0.787003610108.
