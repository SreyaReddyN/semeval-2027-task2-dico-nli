"""Collect metrics.json from completed experiment directories into one CSV."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        path = run / 'metrics.json'
        if path.is_file():
            rows.append({'run': run.name, **json.loads(path.read_text())})
    if not rows:
        parser.error('No metrics.json found in the specified directories')
    with args.output.open('x') as stream:
        pd.DataFrame(rows).sort_values('weighted_f1', ascending=False).to_csv(stream, index=False)


if __name__ == '__main__':
    main()
