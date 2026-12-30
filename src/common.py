"""Shared data access, sampling, metrics and the four base-paper classifiers."""
import os

import numpy as np
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

CLASSES = ["Benign", "ARP_Spoofing", "Recon", "DDoS", "DoS", "MQTT"]
N_JOBS = 6
torch.set_num_threads(N_JOBS)


class Domain:
    """One cached domain; X stays on disk (memory-mapped) until rows are selected."""

    def __init__(self, cache, *tags):
        self.X = [np.load(f"{cache}/{t}_X.npy", mmap_mode="r") for t in tags]
        cat = lambda k: np.concatenate([np.load(f"{cache}/{t}_{k}.npy") for t in tags])
        self.y, self.w, self.pos = cat("y").astype(int), cat("w"), cat("pos")
        self.tag = np.concatenate([np.full(len(x), i, "int8") for i, x in enumerate(self.X)])
        self.grp = cat("grp").astype(int) + 1000 * self.tag
        self.off = np.cumsum([0] + [len(x) for x in self.X])

    def take(self, idx):
        idx = np.asarray(idx)
        out = np.empty((len(idx), self.X[0].shape[1]), "float32")
        for i, x in enumerate(self.X):
            m = (idx >= self.off[i]) & (idx < self.off[i + 1])
            loc = idx[m] - self.off[i]
            order = np.argsort(loc)
            rows = np.empty((len(loc), out.shape[1]), "float32")
            rows[order] = x[loc[order]]
            out[m] = rows
        return out


def natural_fraction(w, idx, frac, rng):
    """Draw `frac` of the ORIGINAL (un-subsampled) rows represented by the cached rows idx."""
    return idx[rng.random(len(idx)) < np.minimum(1.0, frac * w[idx])]


def cap_per_class(y, w, idx, cap, rng):
    """At most `cap` cached rows per class; returns (idx, weights) keeping natural prevalence."""
    keep, wt = [], []
    for c in np.unique(y[idx]):
        i = idx[y[idx] == c]
        j = i if len(i) <= cap else rng.choice(i, cap, replace=False)
        keep.append(j)
        wt.append(w[j] * (w[i].sum() / w[j].sum()))
    p = rng.permutation(sum(map(len, keep)))
    return np.concatenate(keep)[p], np.concatenate(wt)[p]


def metrics(y, proba, w, n_classes):
    """Macro metrics at natural prevalence (w = inverse sampling rate). Macro over classes in y."""
    pred = proba.argmax(1)
    cm = np.zeros((n_classes, n_classes))
    np.add.at(cm, (y, pred), w)
    tp = np.diag(cm)
    sup, prd = cm.sum(1), cm.sum(0)
    p = np.divide(tp, prd, out=np.zeros(n_classes), where=prd > 0)
    r = np.divide(tp, sup, out=np.zeros(n_classes), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(n_classes), where=p + r > 0)
    c = sup > 0
    auc = np.mean([roc_auc_score(y == k, proba[:, k], sample_weight=w) for k in np.flatnonzero(c)])
    out = dict(accuracy=tp.sum() / cm.sum(), precision=p[c].mean(), recall=r[c].mean(),
               f1=f[c].mean(), auc=auc, benign_fpr=1 - r[0],
               missed_attack=cm[1:, 0].sum() / cm[1:].sum())
    out.update({f"f1_{k}": f[k] if k < n_classes and c[k] else np.nan for k in range(6)})
    return out, cm


class FNN:
    """Base-paper network: 3 x 64 ReLU, softmax, Adam 1e-3, early stopping (patience 5)."""

    def __init__(self, n_classes, seed, epochs=40, batch=1024):
        self.k, self.seed, self.epochs, self.batch = n_classes, seed, epochs, batch

    def fit(self, X, y, w):
        torch.manual_seed(self.seed)
        itr, iva = train_test_split(np.arange(len(y)), test_size=0.1, random_state=self.seed)
        d = X.shape[1]
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, self.k))
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        T = [torch.from_numpy(np.ascontiguousarray(a)) for a in
             (X, y.astype("int64"), (w / w.mean()).astype("float32"))]
        ce = torch.nn.CrossEntropyLoss(reduction="none")
        itr = torch.from_numpy(itr)
        best, bad, state = np.inf, 0, None
        for _ in range(self.epochs):
            for b in itr[torch.randperm(len(itr))].split(self.batch):
                loss = (ce(self.net(T[0][b]), T[1][b]) * T[2][b]).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                v = float((ce(self.net(T[0][iva]), T[1][iva]) * T[2][iva]).mean())
            if v < best - 1e-5:
                best, bad = v, 0
                state = {k: t.clone() for k, t in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        self.net.load_state_dict(state)
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            return np.vstack([torch.softmax(self.net(torch.from_numpy(X[i:i + 200_000])), 1).numpy()
                              for i in range(0, len(X), 200_000)])


class Wrapped:
    """sklearn/xgboost estimator with contiguous relabelling and full-width probabilities."""

    def __init__(self, est, k):
        self.est, self.k = est, k

    def fit(self, X, y, w):
        self.c, yy = np.unique(y, return_inverse=True)
        self.est.fit(X, yy, sample_weight=w / w.mean())
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), self.k), "float32")
        out[:, self.c] = self.est.predict_proba(X)
        return out


def base_model(name, k, seed):
    """Hyper-parameters as printed in the base paper."""
    if name == "DT":
        return Wrapped(DecisionTreeClassifier(criterion="gini", max_depth=10, random_state=seed), k)
    if name == "RF":
        return Wrapped(RandomForestClassifier(n_estimators=10, n_jobs=N_JOBS, random_state=seed), k)
    if name == "XGB":
        return Wrapped(xgb.XGBClassifier(objective="multi:softprob" if k > 2 else "binary:logistic",
                                         max_depth=6, learning_rate=0.3, subsample=0.8,
                                         colsample_bytree=0.8, tree_method="hist", n_jobs=N_JOBS,
                                         random_state=seed), k)
    if name == "FNN":
        return FNN(k, seed)
    raise ValueError(name)


class MinMax:
    def fit(self, X):
        self.lo = X.min(0)
        r = X.max(0) - self.lo
        self.r = np.where(r > 0, r, 1)
        return self

    def __call__(self, X):
        return ((X - self.lo) / self.r).astype("float32")


def append_csv(path, rows):
    import pandas as pd
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", index=False, header=not os.path.exists(path))
