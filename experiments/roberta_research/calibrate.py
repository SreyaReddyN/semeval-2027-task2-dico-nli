"""Tune a negative-class logit offset on an isolated grouped holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from ensemble import read_probabilities
from inference import LABELS, decode, export, manifest, read_text
from prepare import audit_frame, text_keys
from stack import verify_isolation


def adjust(probabilities, bias):
    adjusted = probabilities.copy()
    adjusted[:, -1] *= np.exp(bias)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("validation", "validation_probabilities", "evaluation",
                 "evaluation_probabilities", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    validation, evaluation = audit_frame(args.validation), read_text(args.evaluation)
    verify_isolation(validation, evaluation)
    holdout_p = read_probabilities(args.validation_probabilities, validation.instance_id)
    evaluation_p = read_probabilities(args.evaluation_probabilities, evaluation.instance_id)
    grid = (0., -0.3, 0.3, -0.6, 0.6, -0.9, 0.9)
    gold = np.array([LABELS.index(label) for label in validation.label])
    predicted = {bias: decode(validation, adjust(holdout_p, bias))[1] for bias in grid}

    def select(indices):
        return max(grid, key=lambda b: f1_score(gold[indices], predicted[b][indices],
                                                average="weighted", zero_division=0))

    cross_fitted = np.empty_like(gold)
    group_ids = text_keys(validation).map(repr)
    selected_by_fold = []
    for fit_indices, score_indices in GroupKFold(n_splits=5).split(validation, groups=group_ids):
        bias = select(fit_indices)
        selected_by_fold.append(bias)
        cross_fitted[score_indices] = predicted[bias][score_indices]
    baseline = f1_score(gold, predicted[0.], average="weighted", zero_division=0)
    crossfit = f1_score(gold, cross_fitted, average="weighted", zero_division=0)
    # Retain the original probabilities if the grouped cross-fit gives no gain.
    selected = select(np.arange(len(gold))) if crossfit > baseline else 0.
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["numpy", "scikit-learn", "pandas"],
                        [args.validation, args.evaluation, args.validation_probabilities,
                         args.evaluation_probabilities])
    metadata.update(negative_logit_offset=selected, offsets_by_fold=selected_by_fold,
                    crossfit_holdout_weighted_f1=crossfit, baseline_holdout_weighted_f1=baseline)
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    export(evaluation, adjust(evaluation_p, selected), args.output)
    print(json.dumps({"bias": selected, "crossfit": crossfit, "baseline": baseline}))


if __name__ == "__main__":
    main()
