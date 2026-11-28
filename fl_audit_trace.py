"""
Record a real federated-training run (PD vs all others, fold 0 of repeat 0, 4 even sites)
and save every site update and every aggregated global model as raw float64 bytes, plus a
manifest (sizes, sample counts, per-round training time, SHA-256 of each file).
These files are what the blockchain audit experiment hashes, logs and later verifies.

Usage: python fl_audit_trace.py <pads_features.csv> <outdir>
"""
import os
import sys
import json
import time
import hashlib

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fl_core as fc

K, ROUNDS, LOCAL_STEPS, LR = 4, 60, 10, 0.05
LAM = {'lr': 0.3, 'mlp': 0.1}      # most frequently selected values in Experiment 1


def main(features, outdir):
    ids, X, y, sex, _ = fc.load_features(features, 'pd_vs_rest')
    strat = y * 2 + sex
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, strat))
    parts = fc.partition(tr, y, sex, K, 'iid', np.random.default_rng(0))
    mu, sd = fc.std_from_sites([X[p] for p in parts])
    npos = sum(int(y[p].sum()) for p in parts)
    nneg = sum(int(len(p) - y[p].sum()) for p in parts)
    sites = [(fc.std_apply(X[p], mu, sd), y[p], fc.class_weights(y[p], npos, nneg)) for p in parts]
    Xte = fc.std_apply(X[te], mu, sd)

    for model in ('lr', 'mlp'):
        d = X.shape[1]
        p0 = fc.init_params(model, d, 0)
        ups, globs, stamps = {}, {}, []

        def on_update(r, k, p, n):
            ups[(r, k)] = p.copy()

        def on_round(r, g):
            globs[r] = g.copy()
            stamps.append(time.perf_counter())

        t0 = time.perf_counter()
        gfinal = fc.fedavg(model, sites, LAM[model], p0, LR, ROUNDS, LOCAL_STEPS, on_update, on_round)
        times = np.diff([t0] + stamps).tolist()
        m = fc.metrics(y[te], fc.predict(model, gfinal, Xte))

        mdir = os.path.join(outdir, model)
        os.makedirs(mdir, exist_ok=True)
        files = {}
        for r in range(ROUNDS):
            for k in range(K):
                name = f'r{r + 1:03d}_site{k}.f64'
                b = ups[(r, k)].astype('<f8').tobytes()
                open(os.path.join(mdir, name), 'wb').write(b)
                files[name] = hashlib.sha256(b).hexdigest()
            name = f'r{r + 1:03d}_global.f64'
            b = globs[r].astype('<f8').tobytes()
            open(os.path.join(mdir, name), 'wb').write(b)
            files[name] = hashlib.sha256(b).hexdigest()
        manifest = dict(model=model, n_params=int(len(p0)), bytes_per_update=int(len(p0) * 8), sites=K, rounds=ROUNDS,
                        n_samples=[int(len(p)) for p in parts], local_steps=LOCAL_STEPS, lam=LAM[model],
                        train_seconds_per_round=times, train_seconds_total=float(sum(times)),
                        test_metrics={k: float(v) for k, v in m.items()}, sha256=files)
        json.dump(manifest, open(os.path.join(mdir, 'manifest.json'), 'w'))
        print(f'{model}: params={len(p0)} update={len(p0) * 8} B  train={sum(times):.2f}s '
              f'({np.median(times) * 1000:.0f} ms/round)  test AUC={m["auc"]:.3f}  files={len(files)}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
