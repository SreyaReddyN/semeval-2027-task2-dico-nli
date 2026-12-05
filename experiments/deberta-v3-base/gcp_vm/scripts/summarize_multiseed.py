import json, pandas as pd
from pathlib import Path
D = Path.home()/'dico_runs/DeBERTaV3Base_TwoStage_DiCoNLI/multiseed'
rows = [json.loads(p.read_text()) for p in sorted(D.glob('*/results.json'))]
if not rows: print('no results yet'); raise SystemExit
df = pd.DataFrame(rows); df.to_csv(D/'all_runs.csv', index=False)
m = [c for c in df.columns if c.startswith(('single_', 'bidirectional_'))]
print(df[['run', 'best_epoch'] + m].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
g = df.groupby(['objective', 'lambda_end'])[m].agg(['mean', 'std', 'count'])
g.to_csv(D/'summary_mean_std.csv')
for (obj, lam), sub in df.groupby(['objective', 'lambda_end']):
    print(f'\n{obj} (lambda_end={lam}), n={len(sub)}')
    for c in m: print(f'  {c:28s} {sub[c].mean():.4f} ± {sub[c].std(ddof=1) if len(sub) > 1 else float("nan"):.4f}')
# paired (same-seed) differences CE+JS minus CE
a = df[df.objective == 'ce_js'].set_index('seed'); b = df[df.objective == 'ce'].set_index('seed')
common = sorted(set(a.index) & set(b.index))
if common:
    print(f'\nPaired CE+JS minus CE over seeds {common}:')
    for c in m:
        d = a.loc[common, c] - b.loc[common, c]
        print(f'  {c:28s} {d.mean():+.4f} ± {d.std(ddof=1) if len(d) > 1 else float("nan"):.4f}  per-seed {[round(x, 4) for x in d]}')
