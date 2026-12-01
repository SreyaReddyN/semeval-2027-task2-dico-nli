# Bidirectional inference

For each dev item, predict both `(A,B)` and `(B,A)` using the **same saved checkpoint**. Reverse-align the `(B,A)` probabilities using `[0,2,1,3]`, then average the two distributions and use `argmax` to determine the label. This uses no gold labels during prediction and updates no model weights.

Experiment 3 applied this to the retrained baseline; Experiment 2 + bidirectional applied it to the saved reversal-aware model. Score files are in `results/exp3_bidir/` and `results/exp2_bidir/`.
