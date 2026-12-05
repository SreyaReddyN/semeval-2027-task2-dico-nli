"""Combine canonical four-class outputs using fixed weights or majority vote."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import COLUMNS, export, manifest, read_text


def read_probabilities(path, ids):
    frame = pd.read_csv(path, dtype={"instance_id": str})
    if list(frame.columns) != ["instance_id", *COLUMNS]:
        raise ValueError(f"Expected canonical probability columns in {path}")
    if frame.instance_id.duplicated().any() or set(frame.instance_id) != set(ids):
        raise ValueError(f"Prediction IDs differ from input IDs in {path}")
    values = frame.set_index("instance_id").loc[ids, COLUMNS].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values.sum(axis=1), 1)):
        raise ValueError(f"Invalid probabilities in {path}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("probabilities", nargs="+", type=Path)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--vote", action="store_true")
    args = parser.parse_args()
    if args.weights is not None:
        weights = np.asarray(args.weights)
        if (len(weights) != len(args.probabilities) or not np.isfinite(weights).all()
                or (weights < 0).any() or not 0 < weights.sum() < np.inf):
            parser.error("Specify one finite nonnegative weight per model and positive total weight")
    data = read_text(args.data)
    values = np.stack([read_probabilities(path, data.instance_id) for path in args.probabilities])
    if args.vote:
        values = np.eye(len(COLUMNS))[values.argmax(axis=2)]
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["numpy", "pandas"], [args.data, *args.probabilities])
    metadata["probability_kind"] = "vote_fraction" if args.vote else "model_average"
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    export(data, np.average(values, axis=0, weights=args.weights), args.output)


if __name__ == "__main__":
    main()
