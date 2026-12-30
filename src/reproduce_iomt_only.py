"""Base paper, section 5: IoMT-specific models with undersampling or SMOTE (6 classes).

protocol `random` : pooled rows, 80/20 random split (the 16% validation part is carved from the 80%).
protocol `official`: official training files -> official, chronologically later, test files.
Scores are reported on validation (used for choices) and on test (final).
"""
import argparse
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

from common import Domain, MinMax, append_csv, base_model, cap_per_class, metrics


def smote(X, n_new, rng, k=5, ref=20_000):
    """Chawla et al.: interpolate between a minority row and one of its k nearest neighbours.
    Neighbours are searched among at most `ref` rows of the class to bound the cost."""
    if n_new <= 0:
        return X[:0]
    R = X if len(X) <= ref else X[rng.choice(len(X), ref, replace=False)]
    nb = NearestNeighbors(n_neighbors=k + 1, n_jobs=6).fit(R).kneighbors(R, return_distance=False)[:, 1:]
    i = rng.integers(0, len(R), n_new)
    j = nb[i, rng.integers(0, k, n_new)]
    return (R[i] + rng.random((n_new, 1)).astype("float32") * (R[j] - R[i])).astype("float32")


def resample(X, y, w, how, rng):
    n = np.bincount(y, minlength=6)
    if how == "none":
        return X, y, w
    if how == "undersampling":  # every class reduced to the ARP-spoofing count
        i = np.concatenate([rng.choice(np.flatnonzero(y == c), min(n[1], n[c]), replace=False) for c in range(6)])
        return X[i], y[i], np.ones(len(i), "float32")
    new = {c: smote(X[y == c], n[5] - n[c], rng) for c in (0, 1, 2)}  # benign, ARP, recon up to MQTT
    return (np.vstack([X] + list(new.values())),
            np.concatenate([y] + [np.full(len(v), c) for c, v in new.items()]),
            np.concatenate([w] + [np.ones(len(v), "float32") for v in new.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["DT", "RF", "XGB", "FNN"])
    ap.add_argument("--resampling", nargs="+", default=["none", "undersampling", "smote"])
    ap.add_argument("--cap", type=int, default=250_000, help="training rows per class")
    ap.add_argument("--test-cap", type=int, default=100_000)
    a = ap.parse_args()
    mt = Domain(a.cache, "mt_train", "mt_test")
    every = np.arange(len(mt.y))
    for seed in a.seeds:
        for protocol in ("random", "official"):
            rng = np.random.default_rng(seed)
            if protocol == "random":
                p = rng.permutation(every)
                dev, te = p[len(p) // 5:], p[:len(p) // 5]
            else:
                dev, te = rng.permutation(every[mt.tag == 0]), every[mt.tag == 1]
            va, tr = dev[:len(dev) // 5], dev[len(dev) // 5:]
            tr, wtr = cap_per_class(mt.y, mt.w, tr, a.cap, rng)
            va, wva = cap_per_class(mt.y, mt.w, va, a.test_cap, rng)
            te, wte = cap_per_class(mt.y, mt.w, te, a.test_cap, rng)
            Xtr, Xva, Xte = mt.take(tr), mt.take(va), mt.take(te)
            sc = MinMax().fit(Xtr)
            Xtr, Xva, Xte = sc(Xtr), sc(Xva), sc(Xte)
            for how in a.resampling:
                X, y, w = resample(Xtr, mt.y[tr], wtr, how, np.random.default_rng(seed))
                for name in a.models:
                    t0 = time.time()
                    m = base_model(name, 6, seed).fit(X, y, w)
                    rows = []
                    for part, XX, i, ww in (("validation", Xva, va, wva), ("test", Xte, te, wte)):
                        r, _ = metrics(mt.y[i], m.predict_proba(XX), ww, 6)
                        rows.append(dict(protocol=protocol, resampling=how, model=name, part=part, seed=seed,
                                         n_train=len(y), **r))
                    append_csv(f"{a.out}/reproduction_iomt_only.csv", rows)
                    print(protocol, how, name, seed, f"val F1={rows[0]['f1']:.4f} test F1={rows[1]['f1']:.4f}"
                          f" acc={rows[1]['accuracy']:.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
