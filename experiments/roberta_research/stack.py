"""Fit a team meta-model using a dedicated holdout excluded from all base fits."""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from ensemble import read_probabilities
from inference import COLUMNS, LABELS, export, manifest, read_text
from prepare import audit_frame, text_keys


def verify_isolation(meta, evaluation):
    if (set(meta.instance_id) & set(evaluation.instance_id)
            or set(meta.pair_id) & set(evaluation.pair_id)
            or set(text_keys(meta)) & set(text_keys(evaluation))):
        raise ValueError("Meta-training and evaluation overlap")


def stack_features(matrices, features):
    if features == "probability":
        return np.concatenate(matrices, axis=1)
    labels = np.column_stack([matrix.argmax(axis=1) for matrix in matrices])
    if features == "hard":
        return labels
    return np.eye(len(COLUMNS))[labels].reshape(len(labels), -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meta_holdout", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--meta-probabilities", type=Path, nargs="+", required=True)
    parser.add_argument("--eval-probabilities", type=Path, nargs="+", required=True)
    parser.add_argument("--features", choices=["hard", "one-hot", "probability"], required=True)
    parser.add_argument("--estimator", choices=["logistic", "tree"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-models", nargs="+", required=True)
    parser.add_argument("--held-out-from-all-base-fits", action="store_true", required=True,
                        help="Attest that base fitting and selection excluded the meta holdout")
    args = parser.parse_args()
    if (len(args.base_models) != len(set(args.base_models))
            or len(args.meta_probabilities) != len(args.base_models)
            or len(args.eval_probabilities) != len(args.base_models)):
        parser.error("Provide one file per distinct named model, in matching order for both splits")

    meta, evaluation = audit_frame(args.meta_holdout), read_text(args.evaluation)
    verify_isolation(meta, evaluation)
    if set(meta.label) != set(LABELS):
        raise ValueError("Meta holdout must cover all four labels")
    if args.features == "hard" and args.estimator == "logistic":
        parser.error("Raw hard labels are categorical. Use --features one-hot for logistic regression.")
    model = (LogisticRegression(max_iter=300, random_state=args.seed)
             if args.estimator == "logistic" else DecisionTreeClassifier(
                 max_depth=3, min_samples_leaf=10, random_state=args.seed))
    fitting = [read_probabilities(path, meta.instance_id) for path in args.meta_probabilities]
    testing = [read_probabilities(path, evaluation.instance_id) for path in args.eval_probabilities]
    model.fit(stack_features(fitting, args.features), meta.label)
    reorder = [list(model.classes_).index(label) for label in LABELS]
    predictions = model.predict_proba(stack_features(testing, args.features))[:, reorder]
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["scikit-learn", "numpy", "pandas", "joblib"],
                        [args.meta_holdout, args.evaluation, *args.meta_probabilities,
                         *args.eval_probabilities])
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    export(evaluation, predictions, args.output)
    dump(model, args.output / "model.joblib")


if __name__ == "__main__":
    main()
