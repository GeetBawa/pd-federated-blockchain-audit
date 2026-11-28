"""
Experiment 1: centralised vs federated (FedAvg) vs local-only models on PADS features.

Usage: python fl_experiment.py <pads_features.csv> <outdir> [repeats]

Design
  - Tasks: 'pd_vs_rest' (PD vs healthy + other movement disorders), 'pd_vs_hc' (PD vs healthy)
  - Models: logistic regression ('lr'), one-hidden-layer MLP ('mlp')
  - Evaluation: repeated stratified 5-fold CV (stratified by label x sex). Each participant
    is a single sample, so every split is participant-level; the test fold is never used
    for standardisation, class weights, hyper-parameter tuning or training.
  - Simulated hospitals: K=4 sites carved out of each TRAINING fold, either stratified
    ('iid') or label-skewed Dirichlet(alpha=0.5) ('noniid').
  - Methods: central (pooled data), fed (FedAvg), local (each site alone, evaluated on
    the same global test fold; metrics averaged over the 4 site models).
  - L2 strength tuned by inner 3-fold CV on the training fold only (centralised model).
"""
import os
import sys
import time
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fl_core as fc

K_SITES = 4
ROUNDS, LOCAL_STEPS = 60, 10
STEPS_TOTAL = ROUNDS * LOCAL_STEPS
LR_RATE = 0.05
LAM_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
SCHEMES = ('iid', 'noniid')
TASKS = ('pd_vs_rest', 'pd_vs_hc')
MODELS = ('lr', 'mlp')


def central_fit(model, Xtr_raw, ytr, lam, seed):
    mu, sd = fc.std_from_sites([Xtr_raw])
    Xs = fc.std_apply(Xtr_raw, mu, sd)
    w = fc.class_weights(ytr, ytr.sum(), (1 - ytr).sum())
    p = fc.fit_gd(model, fc.init_params(model, Xs.shape[1], seed), Xs, ytr, w, lam, LR_RATE, STEPS_TOTAL)
    return p, mu, sd


def tune_lambda(model, Xtr, ytr, strat_tr, seed):
    from sklearn.metrics import roc_auc_score
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    best, best_auc = None, -1
    for lam in LAM_GRID:
        aucs = []
        for a, b in skf.split(Xtr, strat_tr):
            p, mu, sd = central_fit(model, Xtr[a], ytr[a], lam, seed)
            aucs.append(roc_auc_score(ytr[b], fc.predict(model, p, fc.std_apply(Xtr[b], mu, sd))))
        if np.mean(aucs) > best_auc:
            best, best_auc = lam, float(np.mean(aucs))
    return best


def main(features, outdir, repeats):
    os.makedirs(outdir, exist_ok=True)
    fold_rows, oof_rows, site_rows = [], [], []
    t0 = time.time()
    for task in TASKS:
        ids, X, y, sex, cols = fc.load_features(features, task)
        strat = y * 2 + sex
        d = X.shape[1]
        print(f'[{task}] n={len(y)} PD={int(y.sum())} features={d}', flush=True)
        for rep in range(repeats):
            skf = StratifiedKFold(5, shuffle=True, random_state=rep)
            for fold, (tr, te) in enumerate(skf.split(X, strat)):
                seed = rep * 100 + fold
                base = dict(task=task, rep=rep, fold=fold)
                for model in MODELS:
                    lam = tune_lambda(model, X[tr], y[tr], strat[tr], seed)
                    p, mu, sd = central_fit(model, X[tr], y[tr], lam, seed)
                    prob = fc.predict(model, p, fc.std_apply(X[te], mu, sd))
                    m = fc.metrics(y[te], prob)
                    fold_rows.append({**base, 'model': model, 'method': 'central', 'scheme': '-', 'lam': lam, **m})
                    for i, pr in zip(te, prob):
                        oof_rows.append({**base, 'model': model, 'method': 'central', 'scheme': '-',
                                         'id': ids[i], 'y': y[i], 'sex': sex[i], 'prob': pr})

                    for si, scheme in enumerate(SCHEMES):
                        rng = np.random.default_rng(seed * 10 + si)
                        parts = fc.partition(tr, y, sex, K_SITES, scheme, rng)
                        if model == 'lr':
                            for k, pt in enumerate(parts):
                                site_rows.append({**base, 'scheme': scheme, 'site': k, 'n': len(pt),
                                                  'pd_frac': float(y[pt].mean()), 'male_frac': float(sex[pt].mean())})
                        sitesX = [X[pt] for pt in parts]
                        mu_f, sd_f = fc.std_from_sites(sitesX)          # federated mean / SD
                        npos = sum(int(y[pt].sum()) for pt in parts)
                        nneg = sum(int(len(pt) - y[pt].sum()) for pt in parts)
                        sites = [(fc.std_apply(X[pt], mu_f, sd_f), y[pt], fc.class_weights(y[pt], npos, nneg))
                                 for pt in parts]
                        p0 = fc.init_params(model, d, seed)
                        pg = fc.fedavg(model, sites, lam, p0, LR_RATE, ROUNDS, LOCAL_STEPS)
                        prob = fc.predict(model, pg, fc.std_apply(X[te], mu_f, sd_f))
                        m = fc.metrics(y[te], prob)
                        fold_rows.append({**base, 'model': model, 'method': 'fed', 'scheme': scheme, 'lam': lam, **m})
                        for i, pr in zip(te, prob):
                            oof_rows.append({**base, 'model': model, 'method': 'fed', 'scheme': scheme,
                                             'id': ids[i], 'y': y[i], 'sex': sex[i], 'prob': pr})

                        ms = []
                        for pt in parts:
                            mu_l, sd_l = fc.std_from_sites([X[pt]])
                            w_l = fc.class_weights(y[pt], int(y[pt].sum()), int(len(pt) - y[pt].sum()))
                            pl = fc.fit_gd(model, p0, fc.std_apply(X[pt], mu_l, sd_l), y[pt], w_l, lam, LR_RATE,
                                           STEPS_TOTAL)
                            ms.append(fc.metrics(y[te], fc.predict(model, pl, fc.std_apply(X[te], mu_l, sd_l))))
                        m = {k: float(np.mean([r[k] for r in ms])) for k in ms[0]}
                        fold_rows.append({**base, 'model': model, 'method': 'local', 'scheme': scheme, 'lam': lam, **m})
                print(f'  {task} rep={rep} fold={fold} done  ({time.time() - t0:.0f}s)', flush=True)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(f'{outdir}/fold_metrics.csv', index=False)
    pd.DataFrame(oof_rows).to_csv(f'{outdir}/oof_probs.csv', index=False)
    pd.DataFrame(site_rows).to_csv(f'{outdir}/site_composition.csv', index=False)
    summ = (fold_df.groupby(['task', 'model', 'scheme', 'method'])[['auc', 'sens', 'spec', 'bacc']]
            .agg(['mean', 'std']).round(3))
    summ.to_csv(f'{outdir}/summary.csv')
    print(summ.to_string())
    with open(f'{outdir}/run_info.json', 'w') as f:
        json.dump(dict(repeats=repeats, k_sites=K_SITES, rounds=ROUNDS, local_steps=LOCAL_STEPS, lr=LR_RATE,
                       lam_grid=LAM_GRID, hidden=fc.HIDDEN, clip=fc.CLIP, python=platform.python_version(),
                       numpy=np.__version__, sklearn=sklearn.__version__, seconds=round(time.time() - t0, 1)), f, indent=2)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
