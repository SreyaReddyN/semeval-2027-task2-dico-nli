"""Organizer scoring and the canonical prediction/probability interchange."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from metrics import LABELS

PROB_COLUMNS = ['prob_equivalence', 'prob_forward', 'prob_backward', 'prob_negative']
DETAIL_COLUMNS = [f'prob_{label.lower()}' for label in LABELS]


def score_official(organizer, reference, predictions):
    python = os.environ.get('DICO_SCORER_PYTHON')
    if python:
        command = ('import json,sys; from evaluation_functions.scorer import score_files; '
                   'print(json.dumps(score_files(sys.argv[1], sys.argv[2], '
                   'write_outputs=False).to_dict()))')
        report = json.loads(subprocess.check_output(
            [python, '-c', command, str(reference), str(predictions)],
            env={**os.environ, 'PYTHONPATH': str(Path(organizer).resolve())}, text=True))
    else:
        sys.path.insert(0, str(Path(organizer).resolve()))
        try:
            from evaluation_functions.scorer import score_files
            report = score_files(reference, predictions, write_outputs=False).to_dict()
        finally:
            sys.path.pop(0)
    classification = report['classification']
    negative = classification['per_label']['NEGATIVE_OTHER']
    return {
        **{k: report[k] for k in ('weighted_f1', 'soft_cons', 'hard_cons')},
        **{k: classification[k] for k in ('macro_f1', 'accuracy')},
        **{f'negative_{k}': negative[k] for k in ('precision', 'recall', 'f1', 'support',
                                                  'false_positive', 'false_negative')},
        'reversible_pairs': report['consistency']['reversible_pairs'],
        'total_items': classification['total_instances'],
    }, report


def report_tables(gold, predictions, output):
    paired = gold[['instance_id', 'label']].merge(predictions, on='instance_id',
                                                  validate='one_to_one')
    report = classification_report(paired.label_x, paired.label_y, labels=LABELS,
                                   output_dict=True, zero_division=0)
    pd.DataFrame.from_dict({label: report[label] for label in LABELS},
                           orient='index').to_csv(output / 'classification_report.csv',
                                                  index_label='label')
    pd.DataFrame(confusion_matrix(paired.label_x, paired.label_y, labels=LABELS),
                 index=LABELS, columns=LABELS).to_csv(output / 'confusion_matrix.csv',
                                                      index_label='gold_label')
    return {f'negative_{k}': report['NEGATIVE_OTHER']['f1-score' if k == 'f1' else k]
            for k in ('precision', 'recall', 'f1', 'support')}


def write_predictions(output, ids, probabilities, labels=None):
    frame = pd.DataFrame(probabilities, columns=PROB_COLUMNS)
    frame.insert(0, 'instance_id', list(ids))
    frame.to_csv(output / 'probabilities.csv', index=False)
    if labels is None:
        labels = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    predictions = pd.DataFrame({'instance_id': frame.instance_id, 'label': labels})
    predictions.to_csv(output / 'predictions.csv', index=False)
    return predictions


def read_probabilities(path, ids=None):
    frame = pd.read_csv(path, dtype={'instance_id': str})
    if (not {'instance_id', *PROB_COLUMNS}.issubset(frame.columns)
            or frame.instance_id.isna().any() or frame.instance_id.duplicated().any() or frame.empty):
        raise ValueError('Expected unique IDs and canonical probabilities')
    frame = frame.set_index('instance_id')
    if ids is not None:
        if set(frame.index) != set(ids):
            raise ValueError('Probability IDs do not match the requested split')
        frame = frame.loc[list(ids)]
    matrix = frame[PROB_COLUMNS].to_numpy(float)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or not np.allclose(matrix.sum(1), 1.):
        raise ValueError('Invalid probability distribution')
    return frame.index, matrix


def dump_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')
