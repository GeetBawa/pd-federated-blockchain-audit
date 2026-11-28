"""
Core federated-learning code for the PADS experiments (numpy only).

Models: logistic regression ('lr') and a one-hidden-layer MLP ('mlp'), both with
class-weighted cross-entropy and L2 penalty on the weights. All training uses plain
full-batch gradient descent so that centralised, federated (FedAvg) and local-only
models are trained with the SAME optimiser and the same total number of gradient steps.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HIDDEN = 32
CLIP = 5.0
SUFFIXES = ('_rms', '_p95', '_jerk', '_domfreq', '_logtremor', '_reltremor', '_sentropy', '_scentroid')
LOG_SUFFIXES = ('_rms', '_p95', '_jerk')


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# ----------------------------------------------------------------------------- data
def load_features(path, task):
    """task: 'pd_vs_rest' (PD vs HC+DD) or 'pd_vs_hc' (PD vs healthy controls only)."""
    d = pd.read_csv(path, dtype={'id': str})
    if task == 'pd_vs_hc':
        d = d[d['label'].isin([0, 1])].reset_index(drop=True)
    cols = [c for c in d.columns if c.endswith(SUFFIXES)]
    X = d[cols].astype(float).copy()
    for c in cols:
        if c.endswith(LOG_SUFFIXES):
            X[c] = np.log10(X[c] + 1e-6)
    y = (d['label'] == 1).astype(int).values
    sex = (d['gender'] == 'male').astype(int).values
    return d['id'].values, X.values, y, sex, cols


def std_from_sites(Xs):
    """Federated mean/SD from per-site sufficient statistics (n, sum, sum of squares)."""
    n = sum(len(x) for x in Xs)
    s = sum(x.sum(0) for x in Xs)
    ss = sum((x ** 2).sum(0) for x in Xs)
    mu = s / n
    sd = np.sqrt(np.maximum(ss / n - mu ** 2, 0)) + 1e-8
    return mu, sd


def std_apply(X, mu, sd):
    return np.clip((X - mu) / sd, -CLIP, CLIP)


def class_weights(y, n_pos, n_neg):
    n = n_pos + n_neg
    return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


# ----------------------------------------------------------------------------- models
def n_params(name, d):
    return d + 1 if name == 'lr' else d * HIDDEN + HIDDEN + HIDDEN + 1


def init_params(name, d, seed):
    if name == 'lr':
        return np.zeros(d + 1)
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2.0 / d), size=(d, HIDDEN))
    W2 = rng.normal(0, np.sqrt(1.0 / HIDDEN), size=HIDDEN)
    return np.concatenate([W1.ravel(), np.zeros(HIDDEN), W2, [0.0]])


def _unpack(p, d):
    W1 = p[:d * HIDDEN].reshape(d, HIDDEN)
    b1 = p[d * HIDDEN:d * HIDDEN + HIDDEN]
    W2 = p[d * HIDDEN + HIDDEN:d * HIDDEN + 2 * HIDDEN]
    return W1, b1, W2, p[-1]


def predict(name, p, X):
    d = X.shape[1]
    if name == 'lr':
        return sigmoid(X @ p[:d] + p[d])
    W1, b1, W2, b2 = _unpack(p, d)
    return sigmoid(np.maximum(X @ W1 + b1, 0) @ W2 + b2)


def loss_grad(name, p, X, y, w, lam):
    """Weighted mean cross-entropy + (lam/2)||W||^2 and its gradient. w must sum to len(y)."""
    n, d = X.shape
    g = np.zeros_like(p)
    if name == 'lr':
        pr = sigmoid(X @ p[:d] + p[d])
        r = w * (pr - y) / n
        g[:d] = X.T @ r + lam * p[:d]
        g[d] = r.sum()
        eps = 1e-12
        loss = -(w * (y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))).mean() + 0.5 * lam * (p[:d] ** 2).sum()
        return loss, g
    W1, b1, W2, b2 = _unpack(p, d)
    z = X @ W1 + b1
    a = np.maximum(z, 0)
    pr = sigmoid(a @ W2 + b2)
    r = w * (pr - y) / n
    dz = np.outer(r, W2) * (z > 0)
    gW1 = X.T @ dz + lam * W1
    gW2 = a.T @ r + lam * W2
    g[:d * HIDDEN] = gW1.ravel()
    g[d * HIDDEN:d * HIDDEN + HIDDEN] = dz.sum(0)
    g[d * HIDDEN + HIDDEN:d * HIDDEN + 2 * HIDDEN] = gW2
    g[-1] = r.sum()
    eps = 1e-12
    loss = -(w * (y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))).mean() \
        + 0.5 * lam * ((W1 ** 2).sum() + (W2 ** 2).sum())
    return loss, g


def fit_gd(name, p0, X, y, w, lam, lr, steps):
    p = p0.copy()
    for _ in range(steps):
        p -= lr * loss_grad(name, p, X, y, w, lam)[1]
    return p


def fedavg(name, sites, lam, p0, lr, rounds, local_steps, on_update=None, on_round=None):
    """
    FedAvg. sites: list of (X, y, w). Each round every site runs `local_steps` full-batch
    gradient steps from the current global model; the server averages the returned
    parameters weighted by site sample size.
    on_update(round, site_idx, params, n_k) is called for every site update (used by the
    blockchain audit); on_round(round, global_params) after each aggregation.
    """
    g = p0.copy()
    ns = np.array([len(s[1]) for s in sites], dtype=float)
    for r in range(rounds):
        ups = []
        for k, (X, y, w) in enumerate(sites):
            pk = fit_gd(name, g, X, y, w, lam, lr, local_steps)
            ups.append(pk)
            if on_update is not None:
                on_update(r, k, pk, int(ns[k]))
        g = np.average(np.stack(ups), axis=0, weights=ns)
        if on_round is not None:
            on_round(r, g)
    return g


# ----------------------------------------------------------------------------- sites
def partition(idx, y, sex, k_sites, scheme, rng, alpha=0.5):
    """Split training indices over simulated hospitals ('iid' = stratified, 'noniid' = Dirichlet label skew)."""
    idx = np.asarray(idx)
    if scheme == 'iid':
        sites = [[] for _ in range(k_sites)]
        strat = y[idx] * 2 + sex[idx]
        off = int(rng.integers(k_sites))
        for g in np.unique(strat):
            members = rng.permutation(idx[strat == g])
            for j, i in enumerate(members):
                sites[(j + off) % k_sites].append(i)
                off += 0
        return [np.array(s) for s in sites]
    for _ in range(500):
        sites = [[] for _ in range(k_sites)]
        for c in (0, 1):
            members = rng.permutation(idx[y[idx] == c])
            props = rng.dirichlet(alpha * np.ones(k_sites))
            cuts = (np.cumsum(props) * len(members)).astype(int)[:-1]
            for s, part in zip(sites, np.split(members, cuts)):
                s.extend(part.tolist())
        ok = all(len(s) >= 20 and y[s].sum() >= 5 and (len(s) - y[s].sum()) >= 5 for s in sites)
        if ok:
            return [np.array(s) for s in sites]
    raise RuntimeError('could not build a valid non-IID partition')


# ----------------------------------------------------------------------------- metrics
def metrics(y, prob):
    pred = prob >= 0.5
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {'auc': roc_auc_score(y, prob), 'sens': sens, 'spec': spec, 'bacc': 0.5 * (sens + spec)}
