"""Build a comparison CSV from official reports in one or more run directories."""
import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="append", nargs=3, metavar=("SPLIT", "STATUS", "PATH"),
                        required=True)
    args = parser.parse_args()
    columns = ["run", "split", "status", "epoch", "method", "weighted_f1", "macro_f1",
               "accuracy", "soft_cons", "hard_cons", "instances", "reversible_pairs"]
    rows = []
    for split, status, path in args.run:
        root = Path(path)
        epoch_file = root / "best_epoch.json"
        epoch = json.loads(epoch_file.read_text())["epoch"] if epoch_file.is_file() else ""
        scores_root = root / f"epoch-{epoch:02d}" if epoch else root
        reports = sorted(scores_root.glob("*_scores/scores.json"))
        if not reports:
            rows.append({"run": root.name, "split": split, "status": status})
        for file in reports:
            official = json.loads(file.read_text())
            classification, consistency = official["classification"], official["consistency"]
            rows.append({
                "run": root.name, "split": split, "status": status, "epoch": epoch,
                "method": file.parent.name.removesuffix("_scores"),
                **{key: official[key] for key in ("weighted_f1", "soft_cons", "hard_cons")},
                "macro_f1": classification["macro_f1"], "accuracy": classification["accuracy"],
                "instances": classification["total_instances"],
                "reversible_pairs": consistency["reversible_pairs"],
            })
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
