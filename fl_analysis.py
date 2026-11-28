"""
Analysis of Experiment 1 outputs.
Usage: python fl_analysis.py <results_dir>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R = sys.argv[1]
fold = pd.read_csv(f'{R}/fold_metrics.csv')
oof = pd.read_csv(f'{R}/oof_probs.csv', dtype={'id': str})
sites = pd.read_csv(f'{R}/site_composition.csv')
rng = np.random.default_rng(0)
B = 2000


def boot_auc(y, p):
    n = len(y)
    out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


# 1) pooled out-of-fold AUC (probabilities averaged over repeats) with participant-bootstrap CI
g = (oof.groupby(['task', 'model', 'method', 'scheme', 'id'])
        .agg(prob=('prob', 'mean'), y=('y', 'first'), sex=('sex', 'first')).reset_index())
rows = []
for (task, model, method, scheme), d in g.groupby(['task', 'model', 'method', 'scheme']):
    y, p = d['y'].values, d['prob'].values
    lo, hi = boot_auc(y, p)
    row = dict(task=task, model=model, method=method, scheme=scheme, n=len(d),
               auc=roc_auc_score(y, p), ci_lo=lo, ci_hi=hi)
    for s, name in ((1, 'male'), (0, 'female')):
        m = d['sex'].values == s
        row[f'auc_{name}'] = roc_auc_score(y[m], p[m]) if len(np.unique(y[m])) == 2 else np.nan
        row[f'n_{name}'] = int(m.sum())
    rows.append(row)
pooled = pd.DataFrame(rows).round(3)
pooled.to_csv(f'{R}/pooled_auc_sex_strata.csv', index=False)
print('=== Pooled out-of-fold AUC (95% bootstrap CI) and AUC within each sex ===')
print(pooled.to_string(index=False))

# 2) sex-only reference classifier
print('\n=== AUC of predicting PD from sex alone (confound reference) ===')
for task, d in g[(g.model == 'lr') & (g.method == 'central')].groupby('task'):
    print(f'{task}: {roc_auc_score(d["y"], d["sex"]):.3f}   (PD male fraction {d.loc[d.y == 1, "sex"].mean():.2f} '
          f'vs non-PD {d.loc[d.y == 0, "sex"].mean():.2f})')

# 3) paired fold-level differences
print('\n=== Paired fold-level AUC differences (25 folds; descriptive, folds are not independent) ===')
pv = fold.pivot_table(index=['task', 'model', 'rep', 'fold'], columns=['method', 'scheme'], values='auc')
drows = []
for (task, model), d in pv.groupby(level=[0, 1]):
    for scheme in ('iid', 'noniid'):
        for a, b, lab in ((('fed', scheme), ('central', '-'), 'fed - central'),
                          (('fed', scheme), ('local', scheme), 'fed - local')):
            diff = (d[a] - d[b]).values
            bs = [rng.choice(diff, len(diff)).mean() for _ in range(B)]
            drows.append(dict(task=task, model=model, scheme=scheme, contrast=lab, mean_diff=diff.mean(),
                              ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
diffs = pd.DataFrame(drows).round(3)
diffs.to_csv(f'{R}/paired_differences.csv', index=False)
print(diffs.to_string(index=False))

# 4) heterogeneity of the simulated hospitals
print('\n=== Simulated hospital composition (mean over folds) ===')
comp = (sites.groupby(['scheme', 'site'])[['n', 'pd_frac', 'male_frac']].mean().round(2))
print(comp.to_string())
rg = sites.groupby(['scheme', 'task', 'rep', 'fold'])['pd_frac'].agg(lambda s: s.max() - s.min())
print('\nrange of PD fraction across the 4 sites (mean over folds):')
print(rg.groupby(['scheme', 'task']).mean().round(2).to_string())
