"""Audit Track 1 and create a seeded, stratified train-only validation split."""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from inference import LABELS, REVERSE, fingerprint, read_text


def text_keys(frame):
    def normalized(text):
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).strip().casefold())
    return frame.apply(
        lambda row: tuple(sorted((normalized(row.text1), normalized(row.text2)))), axis=1)


def audit_frame(path):
    frame = read_text(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame["label"] = raw.label
    if not set(frame.label) <= set(LABELS):
        raise ValueError(f"Unknown labels in {path}")
    if "reverse_pair_id" in raw:
        frame["reverse_pair_id"] = raw.reverse_pair_id
    for pair_id, group in frame.groupby("pair_id"):
        a = next(group.itertuples())
        if len(group) == 1 and a.label == LABELS[-1]:
            if getattr(a, "reverse_pair_id", ""):
                raise ValueError(f"Unexpected reciprocal ID for {pair_id}")
            continue
        if len(group) != 2 or LABELS[-1] in set(group.label):
            raise ValueError(f"Invalid group {pair_id}")
        a, b = group.itertuples()
        if ((a.text1, a.text2) != (b.text2, b.text1)
                or LABELS[REVERSE[LABELS.index(a.label)]] != b.label):
            raise ValueError(f"Invalid reversal for {pair_id}")
        if "reverse_pair_id" in frame and (a.reverse_pair_id, b.reverse_pair_id) != (
                b.instance_id, a.instance_id):
            raise ValueError(f"Invalid reciprocal IDs for {pair_id}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-overlaps", action="store_true")
    args = parser.parse_args()
    train, dev = audit_frame(args.train), audit_frame(args.dev)
    train_keys, dev_keys = text_keys(train), text_keys(dev)
    pair_overlap = len(set(train.pair_id) & set(dev.pair_id))
    instance_overlap = len(set(train.instance_id) & set(dev.instance_id))
    text_overlap = len(set(train_keys) & set(dev_keys))
    args.output.mkdir(parents=True)
    summary = {"pair_id_overlap": pair_overlap, "instance_id_overlap": instance_overlap,
               "normalized_unordered_text_overlap": text_overlap, "split_seed": args.seed}
    for name, path, frame, keys in [
        ("train", args.train, train, train_keys), ("dev", args.dev, dev, dev_keys)
    ]:
        summary[name] = {
            "sha256": fingerprint(path), "items": len(frame), "groups": frame.pair_id.nunique(),
            "reversible_pairs": int(frame.pair_id.value_counts().eq(2).sum()),
            "classes": frame.label.value_counts().to_dict(),
            "extra_groups_sharing_normalized_text": frame.pair_id.nunique() - keys.nunique(),
            "duplicate_ordered_rows": int(frame.duplicated(["text1", "text2"]).sum()),
        }
    excluded = train_keys.isin(set(dev_keys)) if args.exclude_overlaps else train_keys.isna()
    excluded = train.pair_id.isin(train.loc[excluded, "pair_id"])
    summary["excluded_train_groups"] = int(train.loc[excluded, "pair_id"].nunique())
    summary["excluded_train_items"] = int(excluded.sum())
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2))
    if pair_overlap or instance_overlap or (text_overlap and not args.exclude_overlaps):
        raise ValueError("Cross-split overlap. See audit.json before training.")
    train, train_keys = train.loc[~excluded], train_keys.loc[~excluded]
    groups = train.assign(key=train_keys).groupby("key", sort=True).label.agg(
        lambda labels: "|".join(sorted(set(labels))))
    # Independent source groups with identical normalized text stay together.
    eligible = groups[groups.map(groups.value_counts()).ge(2)]
    _, validation = train_test_split(list(eligible.index), test_size=0.2,
                                     random_state=args.seed, stratify=eligible.to_numpy())
    mask = train_keys.isin(set(validation))
    if set(train.loc[mask, "pair_id"]) & set(train.loc[~mask, "pair_id"]):
        raise ValueError("A source group crossed the internal split")
    train.to_csv(args.output / "clean_train.csv", index=False)
    train.loc[~mask].to_csv(args.output / "fit.csv", index=False)
    train.loc[mask].to_csv(args.output / "validation.csv", index=False)


if __name__ == "__main__":
    main()
