#!/usr/bin/env python3
"""Combine finished runs into one results table. Standard library only (no GPU, no numpy).

For every run, and for every ensemble of seeds of the same experiment, it scores
four decoding methods with the official scorer:
    single       argmax of P(label | A,B)
    bidir        average P(label | A,B) with the label-reversed P(label | B,A)
    single+neg   single, but NEGATIVE_OTHER only if P(NEG) >= tau
    bidir+neg    bidir,  but NEGATIVE_OTHER only if P(NEG) >= tau
tau is chosen on the held-out val split (never on dev), maximising the mean of
weighted F1, SoftCons and HardCons. Dev is our test set.

Usage:
    python analyze.py --runs runs --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import dico_data as dd

THRESHOLDS = [None] + [round(0.50 + 0.05 * i, 2) for i in range(10)]  # None = plain argmax
METRICS = ("weighted_f1", "soft_cons", "hard_cons")


def load_runs(runs_dir: Path) -> list[dict]:
    runs = []
    for done in sorted(runs_dir.glob("*/done.json")):
        folder = done.parent
        config = json.loads((folder / "config.json").read_text())
        if config.get("smoke"):
            continue
        runs.append(dict(name=folder.name, exp=config["experiment"], track=config["track"], seeds=[config["seed"]],
                         probs=json.loads((folder / "probs.json").read_text()),
                         val_reference=folder / "val_reference.csv"))
    return runs


def average_probs(split_probs: list[dict]) -> dict:
    ids = split_probs[0]["ids"]
    if any(p["ids"] != ids for p in split_probs):
        raise ValueError("cannot ensemble runs with different items")
    n = len(split_probs)
    return {"ids": ids, **{direction: [[sum(p[direction][i][j] for p in split_probs) / n for j in range(len(dd.LABELS))]
                                       for i in range(len(ids))] for direction in ("ab", "ba")}}


def build_ensembles(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for run in runs:
        groups[(run["exp"], run["track"])].append(run)
    ensembles = []
    for (exp, track), members in sorted(groups.items()):
        if len(members) < 2:
            continue
        seeds = sorted(seed for member in members for seed in member["seeds"])
        ensembles.append(dict(
            name=f"{exp}__t{track}__ensemble_{'-'.join(map(str, seeds))}", exp=exp, track=track, seeds=seeds,
            probs={split: average_probs([m["probs"][split] for m in members]) for split in ("val", "dev")},
            val_reference=members[0]["val_reference"]))
    return ensembles


def evaluate_system(system: dict, repo: Path, out_dir: Path) -> list[dict]:
    dev_reference = repo / "final_data/dev" / f"dico_nli_dev_track{system['track']}_reference.csv"
    rows = []
    for base_method in ("single", "bidir"):
        for use_threshold in (False, True):
            candidates = THRESHOLDS if use_threshold else [None]
            best = None
            for tau in candidates:
                val_preds = dd.predict_labels(system["probs"]["val"], base_method, tau)
                val_scores = dd.official_score(system["val_reference"], val_preds, repo)
                objective = sum(val_scores.values()) / 3
                if best is None or objective > best[0] + 1e-9:
                    best = (objective, tau, val_scores)
            _, tau, val_scores = best
            method = base_method + ("+neg" if use_threshold else "")
            dev_preds = dd.predict_labels(system["probs"]["dev"], base_method, tau)
            dev_scores = dd.official_score(dev_reference, dev_preds, repo,
                                           out_dir / "systems" / system["name"] / method)
            rows.append(dict(
                system=system["name"], exp=system["exp"], track=system["track"],
                seeds=" ".join(map(str, system["seeds"])), kind="ensemble" if len(system["seeds"]) > 1 else "run",
                method=method, tau="" if tau is None else tau,
                **{f"val_{k}": round(v, 4) for k, v in val_scores.items()},
                **{f"dev_{k}": round(v, 4) for k, v in dev_scores.items()},
                dev_neg_predictions=sum(label == "NEGATIVE_OTHER" for label in dev_preds.values())))
    return rows


def seed_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row["kind"] == "run":
            groups[(row["exp"], row["track"], row["method"])].append(row)
    summary = []
    for (exp, track, method), members in sorted(groups.items()):
        entry = dict(exp=exp, track=track, method=method, n_seeds=len(members))
        for metric in METRICS:
            values = [m[f"dev_{metric}"] for m in members]
            entry[f"dev_{metric}_mean"] = round(statistics.mean(values), 4)
            entry[f"dev_{metric}_std"] = round(statistics.stdev(values), 4) if len(values) > 1 else ""
        summary.append(entry)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown(rows: list[dict], summary: list[dict]) -> str:
    lines = ["# DiCo-NLI results", "",
             "Dev = official dev split (our test set, never used for selection or tuning). "
             "Val = held-out part of train, used for checkpoint selection and the NEG threshold (tau).", "",
             "## All systems", "",
             "| System | Method | tau | Dev wF1 | Dev SoftCons | Dev HardCons | Dev NEG preds | Val mean |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        val_mean = (r["val_weighted_f1"] + r["val_soft_cons"] + r["val_hard_cons"]) / 3
        lines.append(f"| {r['system']} | {r['method']} | {r['tau']} | {r['dev_weighted_f1']:.4f} | "
                     f"{r['dev_soft_cons']:.4f} | {r['dev_hard_cons']:.4f} | {r['dev_neg_predictions']} | {val_mean:.4f} |")
    multi = [s for s in summary if s["n_seeds"] > 1]
    if multi:
        lines += ["", "## Mean ± std over seeds (single runs only)", "",
                  "| Experiment | Track | Method | Seeds | Dev wF1 | Dev SoftCons | Dev HardCons |", "|---|---|---|---|---|---|---|"]
        for s in multi:
            cells = [f"{s[f'dev_{m}_mean']:.4f} ± {s[f'dev_{m}_std']:.4f}" for m in METRICS]
            lines.append(f"| {s['exp']} | {s['track']} | {s['method']} | {s['n_seeds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs", help="folder containing run folders from train.py")
    parser.add_argument("--out", default="results")
    parser.add_argument("--repo", default=str(dd.DEFAULT_REPO_DIR), help="official task repository (cloned if missing)")
    args = parser.parse_args()

    repo = dd.ensure_official_repo(args.repo)
    runs = load_runs(Path(args.runs))
    if not runs:
        raise SystemExit(f"No finished runs found in {args.runs}")
    systems = runs + build_ensembles(runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for system in systems:
        print(f"Scoring {system['name']} ...")
        rows += evaluate_system(system, repo, out_dir)
    summary = seed_summary(rows)
    write_csv(out_dir / "all_results.csv", rows)
    write_csv(out_dir / "seed_summary.csv", summary)
    report = markdown(rows, summary)
    (out_dir / "results.md").write_text(report)
    print("\n" + report)
    print(f"Wrote {out_dir / 'results.md'}, all_results.csv, seed_summary.csv and per-system predictions/scores.")


if __name__ == "__main__":
    main()
