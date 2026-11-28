import sys
import numpy as np
sys.path.insert(0, sys.argv[2])
import fl_core as fc
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ids, X, y, sex, cols = fc.load_features(sys.argv[1], 'pd_vs_rest')
print('data', X.shape, 'PD frac %.3f' % y.mean(), '| any NaN:', bool(np.isnan(X).any()))

# 1) finite-difference gradient check
rng = np.random.default_rng(0)
Xs = rng.normal(size=(40, 6)); ys = rng.integers(0, 2, 40); w = fc.class_weights(ys, ys.sum(), (1 - ys).sum())
for name in ('lr', 'mlp'):
    p = fc.init_params(name, 6, 1) + rng.normal(0, 0.1, fc.n_params(name, 6))
    _, g = fc.loss_grad(name, p, Xs, ys, w, 0.05)
    num = np.zeros_like(p)
    for i in range(len(p)):
        e = np.zeros_like(p); e[i] = 1e-6
        num[i] = (fc.loss_grad(name, p + e, Xs, ys, w, 0.05)[0] - fc.loss_grad(name, p - e, Xs, ys, w, 0.05)[0]) / 2e-6
    print(f'gradient check {name}: max abs error = {np.abs(g - num).max():.2e}')

# 2) convergence + comparison with scikit-learn on one fold
strat = y * 2 + sex
tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, strat))
mu, sd = fc.std_from_sites([X[tr]])
Xtr, Xte = fc.std_apply(X[tr], mu, sd), fc.std_apply(X[te], mu, sd)
w = fc.class_weights(y[tr], y[tr].sum(), (1 - y[tr]).sum())
for lam in (1e-2, 1e-1):
    for name in ('lr', 'mlp'):
        for lr in (0.01, 0.02, 0.05):
            p = fc.init_params(name, X.shape[1], 0)
            l0 = fc.loss_grad(name, p, Xtr, y[tr], w, lam)[0]
            p = fc.fit_gd(name, p, Xtr, y[tr], w, lam, lr, 500)
            l1 = fc.loss_grad(name, p, Xtr, y[tr], w, lam)[0]
            auc = roc_auc_score(y[te], fc.predict(name, p, Xte))
            print(f'lam={lam:g} {name:3s} lr={lr}: loss {l0:.3f} -> {l1:.3f} | test AUC {auc:.3f}')
n = len(tr)
for lam in (1e-2, 1e-1):
    C = 1.0 / (lam * n)
    sk = LogisticRegression(C=C, class_weight='balanced', max_iter=5000).fit(Xtr, y[tr])
    print(f'sklearn LR (lam={lam:g}, C={C:.4f}) test AUC {roc_auc_score(y[te], sk.predict_proba(Xte)[:, 1]):.3f}')
