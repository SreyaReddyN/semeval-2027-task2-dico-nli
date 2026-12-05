"""Bounded character n-gram diagnostic for the grouped validation split."""
import argparse
import json
import re
from pathlib import Path

from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from inference import LABELS, export, manifest, read_text
from prepare import audit_frame


PAIR_FEATURES = ["overlap", "coverage_first", "coverage_second", "length_difference",
                 "identical"]


def add_pair_features(frame):
    features = []
    for a, b in zip(frame.text1, frame.text2):
        first, second = (set(re.findall(r"\w+", text.casefold())) for text in (a, b))
        common = len(first & second)
        features.append((common / max(1, len(first | second)),
                         common / max(1, len(first)), common / max(1, len(second)),
                         len(first) - len(second), int(a.casefold() == b.casefold())))
    return frame.assign(**dict(zip(PAIR_FEATURES, zip(*features))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pair-features", action="store_true")
    args = parser.parse_args()
    fit, evaluation = audit_frame(args.fit), read_text(args.evaluation)
    transformers = [
        (column, TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2), column)
        for column in ["text1", "text2"]
    ]
    if args.pair_features:
        fit, evaluation = add_pair_features(fit), add_pair_features(evaluation)
        transformers.append(("pair", StandardScaler(), PAIR_FEATURES))
    model = make_pipeline(ColumnTransformer(transformers), LogisticRegression(max_iter=300, random_state=args.seed))
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["pandas", "numpy", "scikit-learn", "joblib"],
                        [args.fit, args.evaluation])
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    model.fit(fit, fit.label)
    reorder = [list(model.classes_).index(label) for label in LABELS]
    export(evaluation, model.predict_proba(evaluation)[:, reorder], args.output)
    dump(model, args.output / "model.joblib")


if __name__ == "__main__":
    main()
