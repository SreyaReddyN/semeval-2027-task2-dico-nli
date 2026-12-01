# Reversal-aware combined loss

Order of labels: `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER`.
Reverse alignment index: `[0, 2, 1, 3]`.

For a pair of sentences `(A,B)` and `(B,A)`:

```text
classification = (CE(logits_AB, label_AB) + CE(logits_BA, label_BA)) / 2
p = softmax(logits_AB)
q = reverse_align(softmax(logits_BA))
consistency = JensenShannon(p, q)
loss = classification + 0.5 * consistency
```

The paired dataset matched 1,283 existing reversed pairs and synthesized 476 missing reversals, producing 1,759 paired training items from 3,042 training rows.

The matched `lambda=0` experiment uses the same pair construction and averages classification loss but excludes the JS term from the gradient.
