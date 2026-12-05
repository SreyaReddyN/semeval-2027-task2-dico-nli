"""Score official predictions and export negative-class errors and disagreements."""
import argparse
import re
from pathlib import Path

import pandas as pd

from metrics import LABELS
from official_outputs import dump_json, read_probabilities, report_tables, score_official


def read_predictions(path):
    return pd.read_csv(path, dtype={'instance_id': str})[['instance_id', 'label']]


def linguistic_features(data):
    def annotate(row):
        a, b = (set(re.findall(r'\w+', text.casefold())) for text in (row.text1, row.text2))
        a_caps, b_caps = (set(re.findall(r'\b[A-Z][a-z]+\b', text))
                         for text in (row.text1, row.text2))
        return {'token_overlap': len(a & b) / max(1, len(a | b)),
                'negation_mismatch': bool(a & {'no', 'not', 'never', 'none'}) !=
                                     bool(b & {'no', 'not', 'never', 'none'}),
                'quantifier_mismatch': a & {'all', 'every', 'some', 'each', 'none'} !=
                                       b & {'all', 'every', 'some', 'each', 'none'},
                'capitalized_token_mismatch': a_caps != b_caps}
    return data.join(pd.DataFrame([annotate(row) for row in data.itertuples()], index=data.index))


def analyze(reference, predictions, organizer, output, probabilities=None, comparisons=(),
            linguistic=False):
    scores, report = score_official(organizer, reference, predictions)
    gold = pd.read_csv(reference, dtype={'instance_id': str})
    pred = read_predictions(predictions)
    data = gold.merge(pred.rename(columns={'label': 'prediction'}),
                      on='instance_id', validate='one_to_one')
    if probabilities:
        _, matrix = read_probabilities(probabilities, data.instance_id)
        data['confidence'] = matrix[range(len(data)), data.prediction.map(LABELS.index)]
    else:
        data['confidence'] = float('nan')
    if linguistic:
        data = linguistic_features(data)
    neg = LABELS[-1]
    output.mkdir(parents=True)
    dump_json(output / 'metrics.json', scores)
    dump_json(output / 'official_scores.json', report)
    report_tables(gold, pred, output)
    data.loc[data.label.eq(neg) & data.prediction.isin(LABELS[1:3])].to_csv(
        output / 'negative_as_entailment.csv', index=False)
    data.loc[data.label.eq(neg) & data.prediction.ne(neg)].to_csv(
        output / 'all_negative_false_negatives.csv', index=False)
    data.loc[data.label.ne(neg) & data.prediction.eq(neg)].to_csv(
        output / 'positive_as_negative.csv', index=False)
    errors = data.loc[data.label.ne(data.prediction)]
    if probabilities:
        errors = errors.sort_values('confidence', ascending=False, kind='stable')
    errors.to_csv(output / 'incorrect_predictions.csv', index=False)
    if comparisons:
        columns = ['prediction']
        for i, path in enumerate(comparisons, start=1):
            score_official(organizer, reference, path)
            column = f'comparison_{i}'
            columns.append(column)
            other = read_predictions(path).set_index('instance_id').label
            data[column] = data.instance_id.map(other)
        data.loc[data[columns].nunique(axis=1).gt(1)].to_csv(output / 'disagreements.csv', index=False)
        dump_json(output / 'comparison_files.json', dict(zip(columns, [predictions, *comparisons])))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference', 'predictions', 'organizer', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--probabilities', type=Path)
    parser.add_argument('--compare', type=Path, action='append', default=[])
    parser.add_argument('--linguistic', action='store_true')
    args = parser.parse_args()
    print(analyze(args.reference, args.predictions, args.organizer, args.output,
                  args.probabilities, args.compare, args.linguistic))


if __name__ == '__main__':
    main()
