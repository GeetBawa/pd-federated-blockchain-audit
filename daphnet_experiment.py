"""
Experiment 3 (secondary dataset): freezing-of-gait (FoG) detection on Daphnet, leave-one-patient-out.

Usage: python daphnet_experiment.py <dataset_fog_release/dataset dir> <outdir>

Design
  - 64 Hz tri-axial accelerometers at ankle (shank), thigh and trunk; annotation 0 = not part of the
    experiment (windows containing it are dropped), 1 = no freeze, 2 = freeze.
  - 4 s windows (256 samples), 2 s step; a window is 'freeze' if >= 50% of its samples are annotated 2.
  - 24 features: for each sensor, orientation-invariant spectrum (sum of the three per-axis Welch spectra):
    log total power (0.5-8 Hz), log locomotor-band power (0.5-3 Hz), log freeze-band power (3-8 Hz),
    log freeze index (freeze/locomotor), dominant frequency, spectral entropy, log RMS, log mean |jerk|.
  - Leave-one-patient-out (10 folds). Training patients act as the federated clients (one client per
    patient). Methods: central (pooled), fed (FedAvg), and the classic freeze-index threshold on the
    ankle sensor (threshold chosen on the training patients only). Regularisation fixed in advance.
  - Local-only models are not defined here: a held-out patient has no local model.
"""
import os
import sys
import glob
import json
import time

import numpy as np
import pandas as pd
from scipy.signal import welch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fl_core as fc

FS, WIN, STEP = 64.0, 256, 128
ROUNDS, LOCAL_STEPS, LR_RATE, LAM = 60, 10, 0.05, 1e-3
SENSORS = ['ankle', 'thigh', 'trunk']
FEATS = ['logtotal', 'logloco', 'logfreeze', 'logFI', 'domfreq', 'sentropy', 'logrms', 'logjerk']


def file_windows(path):
    a = np.loadtxt(path)
    acc, lab = a[:, 1:10], a[:, 10].astype(int)
    n = (len(a) - WIN) // STEP + 1
    starts = np.arange(n) * STEP
    Wa = sliding_window_view(acc, WIN, axis=0)[starts]          # (n, 9, WIN)
    Wl = sliding_window_view(lab, WIN)[starts]                   # (n, WIN)
    keep = (Wl > 0).all(axis=1)
    Wa, Wl = Wa[keep], Wl[keep]
    y = ((Wl == 2).mean(axis=1) >= 0.5).astype(int)
    Wa = Wa - Wa.mean(axis=2, keepdims=True)
    f, P = welch(Wa, fs=FS, nperseg=WIN, noverlap=0, axis=2)     # (n, 9, F)
    P = P.reshape(len(Wa), 3, 3, -1).sum(axis=2)                 # sum 3 axes per sensor -> (n, 3, F)
    tot, loco, frz = (f >= 0.5) & (f <= 8), (f >= 0.5) & (f < 3), (f >= 3) & (f <= 8)
    feats = []
    for s in range(3):
        Ps = P[:, s, :]
        ptot, ploco, pfrz = Ps[:, tot].sum(1) + 1e-9, Ps[:, loco].sum(1) + 1e-9, Ps[:, frz].sum(1) + 1e-9
        ft, pt = f[tot], Ps[:, tot]
        dom = ft[np.argmax(pt, axis=1)]
        p = (pt + 1e-12) / (pt + 1e-12).sum(1, keepdims=True)   # flat (zero-power) window -> uniform -> entropy 1
        ent = -(p * np.log2(p + 1e-12)).sum(1) / np.log2(pt.shape[1])
        rms = np.sqrt((Wa[:, 3 * s:3 * s + 3, :] ** 2).sum(1).mean(1))
        jerk = np.sqrt((np.diff(Wa[:, 3 * s:3 * s + 3, :], axis=2) ** 2).sum(1)).mean(1) * FS
        feats += [np.log10(ptot), np.log10(ploco), np.log10(pfrz), np.log10(pfrz) - np.log10(ploco), dom, ent,
                  np.log10(rms + 1e-9), np.log10(jerk + 1e-9)]
    return np.column_stack(feats), y


def cluster_boot_auc(y, p, pid, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    pats = np.unique(pid)
    idx = {q: np.where(pid == q)[0] for q in pats}
    out = []
    for _ in range(B):
        s = rng.choice(pats, len(pats))
        ii = np.concatenate([idx[q] for q in s])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], p[ii]))
    return np.percentile(out, [2.5, 97.5])


def thr_metrics(y, pred):
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fn, fp = int(((pred == 0) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    return (tp / (tp + fn) if tp + fn else np.nan), (tn / (tn + fp) if tn + fp else np.nan)


def main(ddir, outdir):
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    Xs, ys, ps, runs = [], [], [], []
    for f in sorted(glob.glob(os.path.join(ddir, 'S*R*.txt'))):
        X, y = file_windows(f)
        name = os.path.basename(f)[:-4]
        Xs.append(X); ys.append(y); ps += [name[:3]] * len(y); runs += [name] * len(y)
    X, y, pid = np.vstack(Xs), np.concatenate(ys), np.array(ps)
    names = [f'{s}_{f}' for s in SENSORS for f in FEATS]
    df = pd.DataFrame(X, columns=names); df['patient'] = pid; df['run'] = runs; df['freeze'] = y
    df.to_csv(f'{outdir}/windows_features.csv', index=False)
    print(f'windows={len(y)} freeze={int(y.sum())} ({100 * y.mean():.1f}%) features={X.shape[1]} patients={len(np.unique(pid))}'
          f'  [{time.time() - t0:.0f}s]', flush=True)
    comp = df.groupby('patient')['freeze'].agg(['size', 'sum']).rename(columns={'size': 'windows', 'sum': 'freeze_windows'})
    print(comp.T.to_string())

    patients = sorted(np.unique(pid))
    d = X.shape[1]
    rows, store = [], {}
    for pt in patients:
        te = pid == pt
        tr_p = [q for q in patients if q != pt]
        sites = [np.where(pid == q)[0] for q in tr_p]
        mu, sd = fc.std_from_sites([X[s] for s in sites])
        npos = int(sum(y[s].sum() for s in sites)); nneg = int(sum(len(s) - y[s].sum() for s in sites))
        S = [(fc.std_apply(X[s], mu, sd), y[s], fc.class_weights(y[s], npos, nneg)) for s in sites]
        Xte = fc.std_apply(X[te], mu, sd)
        Xtr = np.vstack([s[0] for s in S]); ytr = np.concatenate([s[1] for s in S]); wtr = np.concatenate([s[2] for s in S])
        for model in ('lr', 'mlp'):
            p0 = fc.init_params(model, d, 0)
            pc = fc.fit_gd(model, p0, Xtr, ytr, wtr, LAM, LR_RATE, ROUNDS * LOCAL_STEPS)
            pf = fc.fedavg(model, S, LAM, p0, LR_RATE, ROUNDS, LOCAL_STEPS)
            for method, params in (('central', pc), ('fed', pf)):
                store[(pt, model, method)] = fc.predict(model, params, Xte)
        # classic freeze-index threshold on the ankle sensor, threshold chosen on training patients only
        fi_idx = names.index('ankle_logFI')
        trmask = ~te
        fpr, tpr, thr = roc_curve(y[trmask], X[trmask, fi_idx])
        t_best = thr[np.argmax(tpr - fpr)]
        store[(pt, 'fi', 'threshold')] = (X[te, fi_idx], t_best)
        print(f'  held-out {pt} done ({time.time() - t0:.0f}s)', flush=True)

    # collect per-patient and pooled metrics
    pooled, allP = {}, {}
    for model, method in [('lr', 'central'), ('lr', 'fed'), ('mlp', 'central'), ('mlp', 'fed'), ('fi', 'threshold')]:
        P, Y, G = [], [], []
        for pt in patients:
            te = pid == pt
            v = store[(pt, model, method)]
            if model == 'fi':
                score, t = v
                prob, pred = score, (score >= t).astype(int)
            else:
                prob, pred = v, (v >= 0.5).astype(int)
            sens, spec = thr_metrics(y[te], pred)
            auc = roc_auc_score(y[te], prob) if 0 < y[te].sum() < te.sum() else np.nan
            rows.append(dict(patient=pt, model=model, method=method, windows=int(te.sum()), freeze_windows=int(y[te].sum()),
                             auc=auc, sens=sens, spec=spec))
            P.append(prob); Y.append(y[te]); G += [pt] * int(te.sum())
            if model == 'fi':
                pooled.setdefault((model, method), {'pred': []})['pred'].append(pred)
            else:
                pooled.setdefault((model, method), {'pred': []})['pred'].append(pred)
        P, Y, G = np.concatenate(P), np.concatenate(Y), np.array(G)
        allP[(model, method)] = (P, Y, G)
        pr = np.concatenate(pooled[(model, method)]['pred'])
        sens, spec = thr_metrics(Y, pr)
        lo, hi = cluster_boot_auc(Y, P, G)
        pooled[(model, method)] = dict(model=model, method=method, auc=roc_auc_score(Y, P), ci_lo=lo, ci_hi=hi,
                                       sens=sens, spec=spec, bacc=0.5 * (sens + spec))
    pp = pd.DataFrame(rows)
    pp.to_csv(f'{outdir}/per_patient.csv', index=False)
    pool = pd.DataFrame(list(pooled.values())).round(3)
    pool.to_csv(f'{outdir}/pooled.csv', index=False)
    print('\n=== POOLED over all held-out patients (cluster-bootstrap 95% CI over patients) ===')
    print(pool.to_string(index=False))
    print('\n=== Per-patient AUC (patients with freeze windows) ===')
    print(pp[pp.freeze_windows > 0].pivot_table(index='patient', columns=['model', 'method'], values='auc').round(3).to_string())
    print('\n=== Per-patient specificity (all patients) ===')
    print(pp.pivot_table(index='patient', columns=['model', 'method'], values='spec').round(3).to_string())
    w = pp[(pp.freeze_windows > 0)]
    for model in ('lr', 'mlp'):
        a = w[(w.model == model) & (w.method == 'fed')].set_index('patient')['auc']
        b = w[(w.model == model) & (w.method == 'central')].set_index('patient')['auc']
        print(f'{model}: mean per-patient AUC fed {a.mean():.3f} vs central {b.mean():.3f}; max |diff| {np.abs(a - b).max():.4f}')
    fi = w[w.model == 'fi'].set_index('patient')['auc']
    print(f'freeze-index baseline mean per-patient AUC {fi.mean():.3f}')
    # sensitivity: drop windows in which any sensor is flat (zero spectral power in 0.5-8 Hz)
    flat = (X[:, [names.index(f'{s}_logtotal') for s in SENSORS]] < -8.9).any(axis=1)
    print(f'\nflat-sensor windows: {int(flat.sum())} ({100 * flat.mean():.1f}%), freeze among them: {int(y[flat].sum())}')
    print(pd.Series(pid[flat]).value_counts().sort_index().to_string())
    order = np.concatenate([np.where(pid == pt)[0] for pt in patients])      # pooled arrays follow patient order
    keep = ~flat[order]
    sens_rows = []
    for (model, method), (P, Y, G) in allP.items():
        lo, hi = cluster_boot_auc(Y[keep], P[keep], G[keep])
        sens_rows.append(dict(model=model, method=method, auc_all=roc_auc_score(Y, P),
                              auc_no_flat=roc_auc_score(Y[keep], P[keep]), ci_lo=lo, ci_hi=hi))
    sens = pd.DataFrame(sens_rows).round(3)
    sens.to_csv(f'{outdir}/sensitivity_no_flat_windows.csv', index=False)
    print('\n=== Sensitivity: pooled AUC with vs without flat-sensor windows ===')
    print(sens.to_string(index=False))
    json.dump(dict(win=WIN, step=STEP, fs=FS, rounds=ROUNDS, local_steps=LOCAL_STEPS, lr=LR_RATE, lam=LAM,
                   windows=int(len(y)), freeze_windows=int(y.sum()), seconds=round(time.time() - t0, 1)),
              open(f'{outdir}/run_info.json', 'w'), indent=2)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
