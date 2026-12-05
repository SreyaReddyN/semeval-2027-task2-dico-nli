"""Fit a NEGATIVE_OTHER threshold on internal data, then apply without labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from hard_negative_augmentation import pair_keys
from metrics import LABELS
from official_outputs import dump_json, read_probabilities, write_predictions


def threshold_labels(probabilities, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0, 1]')
    best = probabilities[:, :3].argmax(1)
    return np.asarray(LABELS)[np.where(probabilities[:, 3] >= threshold, 3, best)]


def fingerprints(data):
    import hashlib

    def digest(value):
        return hashlib.sha256(str(value).encode()).hexdigest()
    return {'ids': sorted(map(digest, data.instance_id)),
            'groups': sorted({digest(x) for x in data.pair_id}),
            'texts': sorted({digest(x) for x in pair_keys(data)})}


def check_isolation(left, right):
    if any(set(left[key]) & set(right[key]) for key in left):
        raise ValueError('Calibration overlaps the protected split by ID, group or text')


def read_data(path):
    result = pd.read_csv(path, dtype=str)
    needed = ['instance_id', 'pair_id', 'text1', 'text2']
    if (result.empty or result[needed].isna().any().any()
            or result.instance_id.duplicated().any()):
        raise ValueError('Expected complete unique calibration or inference metadata')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    fit = sub.add_parser('fit')
    apply = sub.add_parser('apply')
    for command in (fit, apply):
        for name in ('input', 'probabilities', 'output'):
            command.add_argument(name, type=Path)
    fit.add_argument('--protect', type=Path, action='append', required=True,
                     help='Protected split CSV. Repeat for official dev, fit, and checkpoint validation.')
    apply.add_argument('--threshold-file', type=Path, required=True)
    args = parser.parse_args()
    frame = read_data(args.input)
    _, matrix = read_probabilities(args.probabilities, frame.instance_id)
    keys = fingerprints(frame)
    if args.mode == 'fit':
        for protected in args.protect:
            check_isolation(keys, fingerprints(read_data(protected)))
        if set(frame.label) != set(LABELS):
            raise ValueError('Calibration requires all four gold classes')
        grid = [.5, .2, .25, .3, .35, .4, .45, .55, .6, .65, .7, .75, .8]
        scores = {value: f1_score(frame.label, threshold_labels(matrix, value),
                                 labels=LABELS, average='weighted', zero_division=0)
                  for value in grid}
        baseline = f1_score(frame.label, np.asarray(LABELS)[matrix.argmax(1)],
                            labels=LABELS, average='weighted', zero_division=0)
        value = max(scores, key=scores.get)
        result = {'threshold': value if scores[value] > baseline else None,
                  'argmax_weighted_f1': baseline, 'grid': scores, 'calibration': keys}
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2)
    else:
        fitted = json.loads(args.threshold_file.read_text())
        check_isolation(fitted['calibration'], keys)
        value = fitted['threshold']
        args.output.mkdir(parents=True)
        labels = None if value is None else threshold_labels(matrix, value)
        write_predictions(args.output, frame.instance_id, matrix, labels)
        dump_json(args.output / 'decision.json', {'negative_threshold': value,
                                                  'fit_artifact': args.threshold_file})


if __name__ == '__main__':
    main()
