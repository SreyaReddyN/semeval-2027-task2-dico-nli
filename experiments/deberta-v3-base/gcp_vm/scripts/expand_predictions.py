"""Rebuild results/dev_predictions_all_runs.csv from results/dev_predictions_compact.json.

The compact file stores, for every run x inference mode, one string with one label code per dev item
(E = EQUIVALENCE, F = FORWARD_ENTAILMENT, B = BACKWARD_ENTAILMENT, N = NEGATIVE_OTHER), in the order
of the sorted instance ids. Ids are stored as tokens '<7-digit number><variants>', where variants is
'f' (flipped), 'o' (original) or 'fo' (both).

Usage: python3 scripts/expand_predictions.py [--full-labels]
"""
import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent.parent / 'results'
data = json.loads((here / 'dev_predictions_compact.json').read_text())
names = {'f': 'flipped', 'o': 'original'}
ids = [data['id_format'].format(num=tok[:7], variant=names[v]) for tok in data['ids'].split() for v in tok[7:]]
cols = list(data['columns'])
for c in cols:
    assert len(data['columns'][c]) == len(ids), c
full = {'E': 'EQUIVALENCE', 'F': 'FORWARD_ENTAILMENT', 'B': 'BACKWARD_ENTAILMENT', 'N': 'NEGATIVE_OTHER'}
lab = (lambda x: full[x]) if '--full-labels' in sys.argv else (lambda x: x)
lines = [','.join(['instance_id'] + cols)]
for i, iid in enumerate(ids):
    lines.append(','.join([iid] + [lab(data['columns'][c][i]) for c in cols]))
out = here / 'dev_predictions_all_runs.csv'
out.write_text('\n'.join(lines) + '\n')
print(f'wrote {out} ({len(ids)} rows, {len(cols)} columns)')
