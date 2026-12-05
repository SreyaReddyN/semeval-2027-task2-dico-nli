"""Export canonical probabilities and compare independent and joint predictions."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
REVERSE = [0, 2, 1, 3]
COLUMNS = ["prob_equivalence", "prob_forward", "prob_backward", "prob_negative"]
BASELINE = Path(__file__).resolve().parents[1] / "roberta-base"


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decode(data, probability):
    data = data.reset_index(drop=True)
    if data.instance_id.isna().any() or data.instance_id.duplicated().any():
        raise ValueError("Missing or duplicate IDs")
    if (probability.shape != (len(data), 4) or not np.isfinite(probability).all()
            or (probability < 0).any() or not np.allclose(probability.sum(axis=1), 1)):
        raise ValueError("Invalid four-class probability matrix")
    independent = probability.argmax(axis=1)
    joint = independent.copy()
    for pair_id, group in data.groupby("pair_id", sort=False):
        if len(group) == 1:
            continue
        if len(group) != 2:
            raise ValueError(f"Unexpected group size for {pair_id}")
        a, b = group.itertuples()
        if (a.text1, a.text2) != (b.text2, b.text1):
            raise ValueError(f"Texts do not reverse for {pair_id}")
        log_a = np.log(np.clip(probability[a.Index], 1e-30, 1))
        log_b = np.log(np.clip(probability[b.Index, REVERSE], 1e-30, 1))
        label = int((log_a + log_b).argmax())
        joint[a.Index], joint[b.Index] = label, REVERSE[label]
    return independent, joint


def export(data, probability, output):
    data = data.reset_index(drop=True)
    independent, joint = decode(data, probability)
    canonical = pd.DataFrame(probability, columns=COLUMNS)
    canonical.insert(0, "instance_id", data.instance_id)
    canonical.to_csv(output / "probabilities.csv", index=False)
    for name, indices in [("independent", independent), ("joint", joint)]:
        pd.DataFrame({"instance_id": data.instance_id, "label": np.asarray(LABELS)[indices]}
                     ).to_csv(output / f"{name}.csv", index=False)


def read_text(path):
    columns = ["instance_id", "pair_id", "text1", "text2"]
    data = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    if data.empty or (data == "").any().any() or data.instance_id.duplicated().any():
        raise ValueError("Empty input, missing fields, or duplicate IDs")
    return data


def manifest(args, packages, inputs):
    repository = BASELINE.parents[1]
    marker = repository / "SOURCE_REVISION"
    commit = (marker.read_text().strip() if marker.is_file() else subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip())
    return {
        "experiment_id": args.output.name,
        "git_commit": commit,
        "arguments": vars(args),
        "sha256": {str(path): fingerprint(path) for path in inputs},
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
    }


def main():
    import sys
    import torch

    sys.path.insert(0, str(BASELINE))
    from export_roberta_probabilities import predict_probs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = read_text(args.data)
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["torch", "transformers", "pandas", "numpy"],
                        [args.data, *sorted(p for p in args.checkpoint.iterdir() if p.is_file())])
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    probabilities = predict_probs(
        args.checkpoint, data, torch.device(args.device), args.batch_size, args.max_length)
    export(data, probabilities, args.output)


if __name__ == "__main__":
    main()
