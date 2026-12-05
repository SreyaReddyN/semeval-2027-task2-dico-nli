"""Replay a locally generated semantic checkpoint without refitting."""
import argparse
import json
from pathlib import Path

import torch
from joblib import load

from inference import LABELS, export, manifest, read_text
from semantic import embeddings, enrich, nli_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    source = args.checkpoint.parents[1] / "manifest.json"
    settings = json.loads(source.read_text())["arguments"]
    evaluation = read_text(args.evaluation)
    vectors = embeddings([evaluation], settings["model"], settings["revision"])
    nli = None
    if settings.get("nli_model"):
        nli = nli_outputs([evaluation], settings["nli_model"], settings["nli_revision"])
    frame, _ = enrich(evaluation, vectors, nli)
    model = load(args.checkpoint)
    reorder = [list(model.classes_).index(label) for label in LABELS]
    args.output.mkdir(parents=True)
    metadata = manifest(args, ["torch", "transformers", "scikit-learn", "joblib"],
                        [args.checkpoint, source, args.evaluation])
    (args.output / "manifest.json").write_text(json.dumps(metadata, default=str, indent=2))
    export(evaluation, model.predict_proba(frame)[:, reorder], args.output)


if __name__ == "__main__":
    main()
