# ModernBERT experiment log

The commits in this curated repository were made when it was assembled, not on each experiment's original execution date.

## Baseline

- Model: `answerdotai/ModernBERT-base`, approximately 149.6M parameters with classification head.
- Standard classification-only training with a four-label classifier.
- First baseline: recorded official dev Weighted F1 0.797633271, SoftCons 0.848375451264, HardCons 0.801444043321. Original checkpoint not retained.
- Retrained baseline: Weighted F1 0.718947705806, SoftCons 0.779783393502, HardCons 0.700361010830. Best epoch 4, stopped after epoch 7. Large variation from first baseline requires further reproducibility checks.

## Experimental design caveat

The paired method groups previously included reversed rows as one item and synthesizes missing reversals. This shifts effective example sampling/class balance. Therefore comparisons between baseline and paired training conflate multiple changes. The `lambda=0` control is essential.
