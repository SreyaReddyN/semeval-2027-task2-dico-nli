"""Data, splits, decoding and scoring helpers for SemEval 2027 Task 2 (DiCo-NLI).

Standard library only, so the same helpers work in Colab (training) and on a
laptop without a GPU (analysis).
"""
from __future__ import annotations

import csv
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}
REVERSE_LABEL = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
# Column j of the aligned reverse distribution is column REVERSE_INDEX[j] of the
# distribution predicted for the swapped input: P(A,B is FWD) ~ P(B,A is BWD).
REVERSE_INDEX = [LABEL2ID[REVERSE_LABEL[label]] for label in LABELS]
NEG = LABEL2ID["NEGATIVE_OTHER"]

OFFICIAL_REPO_URL = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git"
DEFAULT_REPO_DIR = Path(__file__).resolve().parent / "SemEval-2027-Task-2-DiCo-NLI"

# Held-out validation split carved from the official train file. Fixed for every
# experiment so all runs are selected and tuned on the same items, and the
# official dev split stays untouched as our test set.
SPLIT_SEED = 2027
VAL_FRACTION = 0.15

REQUIRED_COLUMNS = {"instance_id", "pair_id", "text1", "text2", "label"}


# --------------------------------------------------------------------------- data
def ensure_official_repo(repo_dir: str | Path = DEFAULT_REPO_DIR) -> Path:
    """Clone the official task repository (data + scorer) if it is not there yet."""
    repo_dir = Path(repo_dir)
    if not (repo_dir / "final_data").is_dir():
        print(f"Cloning official task repository into {repo_dir} ...")
        subprocess.run(["git", "clone", "--depth", "1", OFFICIAL_REPO_URL, str(repo_dir)], check=True)
    return repo_dir


def read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_track(repo_dir: str | Path, track: int) -> tuple[list[dict], list[dict], Path]:
    """Return (train rows, dev rows, path of the official dev reference file)."""
    repo_dir = Path(repo_dir)
    train_path = repo_dir / "final_data/train" / f"dico_nli_train_track{track}_participant_labeled.csv"
    dev_path = repo_dir / "final_data/dev" / f"dico_nli_dev_track{track}_participant_labeled.csv"
    dev_reference = repo_dir / "final_data/dev" / f"dico_nli_dev_track{track}_reference.csv"
    for path in (train_path, dev_path, dev_reference):
        if not path.is_file():
            raise FileNotFoundError(f"Missing official file: {path}")
    train, dev = read_rows(train_path), read_rows(dev_path)
    for name, rows in (("train", train), ("dev", dev)):
        missing = REQUIRED_COLUMNS - set(rows[0])
        if missing:
            raise ValueError(f"{name} file lacks columns {missing}")
        bad = {row["label"] for row in rows} - set(LABELS)
        if bad:
            raise ValueError(f"{name} file has unknown labels {bad}")
    if {row["instance_id"] for row in train} & {row["instance_id"] for row in dev}:
        raise ValueError("train and dev share instance ids")
    return train, dev, dev_reference


def find_reverse_partners(rows: list[dict]) -> dict[str, str]:
    """Map instance_id -> instance_id of its reversed counterpart (same pair_id, texts swapped).

    Only rows with a reversible label get a partner. Works for every track,
    including the mixed-language track where one pair_id has many variants.
    """
    by_key: dict[tuple, list[str]] = defaultdict(list)
    label_of = {}
    for row in rows:
        by_key[(row["pair_id"], row["text1"], row["text2"])].append(row["instance_id"])
        label_of[row["instance_id"]] = row["label"]
    partners: dict[str, str] = {}
    for row in rows:
        if row["label"] == "NEGATIVE_OTHER" or row["instance_id"] in partners:
            continue
        candidates = [
            other for other in by_key.get((row["pair_id"], row["text2"], row["text1"]), [])
            if other != row["instance_id"] and other not in partners
            and label_of[other] == REVERSE_LABEL[row["label"]]
        ]
        if candidates:
            partners[row["instance_id"]] = candidates[0]
            partners[candidates[0]] = row["instance_id"]
    return partners


def split_train_val(rows: list[dict], val_fraction: float = VAL_FRACTION,
                    seed: int = SPLIT_SEED) -> tuple[list[dict], list[dict]]:
    """Hold out whole source pairs (grouped by pair_id), stratified by pair type.

    Both directions (and all language variants) of a pair land on the same side,
    mirroring how the official splits were built.
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["pair_id"]].append(row)
    by_kind: dict[str, list[str]] = defaultdict(list)
    for pair_id in sorted(groups):
        label = groups[pair_id][0]["label"]
        kind = "NEG" if label == "NEGATIVE_OTHER" else "EQ" if label == "EQUIVALENCE" else "ENT"
        by_kind[kind].append(pair_id)
    rng = random.Random(seed)
    val_ids: set[str] = set()
    for kind in sorted(by_kind):
        ids = by_kind[kind]
        rng.shuffle(ids)
        val_ids.update(ids[: round(len(ids) * val_fraction)])
    fit = [row for row in rows if row["pair_id"] not in val_ids]
    val = [row for row in rows if row["pair_id"] in val_ids]
    return fit, val


def write_reference(rows: list[dict], path: str | Path) -> Path:
    """Write a reference file in the official scorer format for our own split."""
    partners = find_reverse_partners(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance_id", "pair_id", "reverse_pair_id", "label"])
        for row in rows:
            writer.writerow([row["instance_id"], row["pair_id"], partners.get(row["instance_id"], ""), row["label"]])
    return path


def build_reversal_pairs(rows: list[dict], neg_flip: bool) -> tuple[list[tuple[dict, dict | None]], dict]:
    """Pair every reversible row with its reversed counterpart for Stage 2 training.

    NEGATIVE_OTHER rows exist in one direction only. With neg_flip=True a
    synthetic reversed copy (also NEGATIVE_OTHER) is added, which is what the
    original two-stage notebook did. With neg_flip=False they stay single.
    """
    partners = find_reverse_partners(rows)
    by_id = {row["instance_id"]: row for row in rows}
    used: set[str] = set()
    pairs: list[tuple[dict, dict | None]] = []
    counts = dict(rows=len(rows), matched_pairs=0, synthetic_neg_flips=0, single_neg=0, unpaired_reversible=0)
    for row in rows:
        if row["instance_id"] in used:
            continue
        used.add(row["instance_id"])
        partner_id = partners.get(row["instance_id"])
        if partner_id is not None:
            used.add(partner_id)
            pairs.append((row, by_id[partner_id]))
            counts["matched_pairs"] += 1
        elif row["label"] == "NEGATIVE_OTHER" and neg_flip:
            flipped = dict(row, instance_id=row["instance_id"] + "__synthetic_flip",
                           text1=row["text2"], text2=row["text1"])
            pairs.append((row, flipped))
            counts["synthetic_neg_flips"] += 1
        else:
            pairs.append((row, None))
            counts["single_neg" if row["label"] == "NEGATIVE_OTHER" else "unpaired_reversible"] += 1
    counts["pairs"] = len(pairs)
    return pairs, counts


# ----------------------------------------------------------------------- decoding
def combine_bidirectional(p_ab: list[float], p_ba: list[float]) -> list[float]:
    """Average P(label | A,B) with the label-reversed P(label | B,A)."""
    return [(p_ab[j] + p_ba[REVERSE_INDEX[j]]) / 2 for j in range(len(LABELS))]


def decode(probs: list[float], neg_threshold: float | None = None) -> int:
    """Argmax, or: predict NEGATIVE_OTHER only if P(NEG) >= threshold, else the best other label."""
    if neg_threshold is None:
        return max(range(len(probs)), key=probs.__getitem__)
    if probs[NEG] >= neg_threshold:
        return NEG
    return max((j for j in range(len(probs)) if j != NEG), key=probs.__getitem__)


def method_probs(p_ab: list[float], p_ba: list[float], method: str) -> list[float]:
    if method == "single":
        return p_ab
    if method == "bidir":
        return combine_bidirectional(p_ab, p_ba)
    raise ValueError(f"unknown method {method!r}")


def predict_labels(split_probs: dict, method: str, neg_threshold: float | None = None) -> dict[str, str]:
    """split_probs = {'ids': [...], 'ab': [[4 floats]...], 'ba': [[4 floats]...]} -> {id: label}."""
    return {
        instance_id: ID2LABEL[decode(method_probs(p_ab, p_ba, method), neg_threshold)]
        for instance_id, p_ab, p_ba in zip(split_probs["ids"], split_probs["ab"], split_probs["ba"])
    }


# ------------------------------------------------------------------------ scoring
def _import_scorer(repo_dir: str | Path):
    repo_dir = str(Path(repo_dir).resolve())
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from evaluation_functions.scorer import score_files  # official scorer
    return score_files


def write_predictions(predictions: dict[str, str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance_id", "label"])
        for instance_id, label in predictions.items():
            writer.writerow([instance_id, label])
    return path


def official_score(reference_path: str | Path, predictions: dict[str, str], repo_dir: str | Path,
                   output_dir: str | Path | None = None) -> dict[str, float]:
    """Score with the official scorer. With output_dir, keep predictions.csv + scores.json there."""
    score_files = _import_scorer(repo_dir)
    if output_dir is not None:
        output_dir = Path(output_dir)
        pred_path = write_predictions(predictions, output_dir / "predictions.csv")
        report = score_files(reference_path, pred_path, output_dir=output_dir, write_outputs=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            pred_path = write_predictions(predictions, Path(tmp) / "predictions.csv")
            report = score_files(reference_path, pred_path, write_outputs=False)
    return {"weighted_f1": report.weighted_f1, "soft_cons": report.soft_cons, "hard_cons": report.hard_cons}
