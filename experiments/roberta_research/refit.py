"""Retrain a selected study configuration and save a reloadable checkpoint."""
import argparse
import json
from pathlib import Path

from inference import fingerprint
from train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("winner", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    winner = json.loads(args.winner.read_text())
    settings = {**winner["configuration"], **winner["parameters"]}
    settings.setdefault("freeze_bottom_layers", 0)
    settings.setdefault("selection_decoder", "independent")
    for key in ("freeze_embeddings", "gradient_checkpointing", "fixed_padding"):
        settings.setdefault(key, False)
    for key in ("fit", "validation", "organizer"):
        settings[key] = Path(settings[key])
    expected = settings.pop("dataset_sha256")
    if [fingerprint(settings[key]) for key in ("fit", "validation")] != expected:
        raise ValueError("Study dataset fingerprints differ from the inputs")
    if args.seed is not None:
        settings["seed"] = args.seed
    args.output.mkdir(parents=True)
    (args.output / "selected_trial.json").write_text(json.dumps(winner, indent=2))
    try:
        fit(argparse.Namespace(**settings, output=args.output, patience=3, metrics_only=False))
    except Exception as error:
        (args.output / "errors.txt").write_text(f"{type(error).__name__}: {error}\n")
        raise


if __name__ == "__main__":
    main()
