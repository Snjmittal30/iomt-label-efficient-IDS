"""Base paper, experiments 1-3: baseline, generalization and extension contexts.

exp1: shared attacks only.  exp23: MQTT added to the IoMT side.
protocol `random` : all CICIoMT2024 rows pooled; the 0.1% extension sample is drawn at random and the
                    remaining 99.9% is the test set (base-paper protocol).
protocol `official`: the 0.1% sample comes from the official training files only and the test set is
                    the official, chronologically later, test files.
"""
import argparse
import time

import numpy as np

from common import Domain, MinMax, append_csv, base_model, cap_per_class, metrics, natural_fraction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["DT", "RF", "XGB", "FNN"])
    ap.add_argument("--cap", type=int, default=150_000, help="IoT training rows per class")
    ap.add_argument("--test-cap", type=int, default=100_000, help="test rows per class")
    a = ap.parse_args()
    iot, mt = Domain(a.cache, "iot"), Domain(a.cache, "mt_train", "mt_test")
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(iot.y))
        cut = int(0.8 * len(perm))
        itr, wtr = cap_per_class(iot.y, iot.w, perm[:cut], a.cap, rng)
        ite, wte = cap_per_class(iot.y, iot.w, perm[cut:], a.test_cap, rng)
        Xtr, ytr, Xte, yte = iot.take(itr), iot.y[itr], iot.take(ite), iot.y[ite]
        source = {}  # the source-only model does not depend on the experiment or protocol
        for exp in ("exp1", "exp23"):
            allowed = np.flatnonzero(mt.y < (5 if exp == "exp1" else 6))
            for protocol in ("random", "official"):
                pool = allowed if protocol == "random" else allowed[mt.tag[allowed] == 0]
                few = natural_fraction(mt.w, pool, 0.001, rng)
                rest = np.setdiff1d(allowed, few) if protocol == "random" else allowed[mt.tag[allowed] == 1]
                te, w_mt = cap_per_class(mt.y, mt.w, rest, a.test_cap, rng)
                Xf, yf, Xm, ym = mt.take(few), mt.y[few], mt.take(te), mt.y[te]
                for k in (5 if exp == "exp1" else 6, 2):
                    lab = (lambda v: v) if k > 2 else (lambda v: (v > 0).astype(int))
                    for name in a.models:
                        for ctx in ("source", "extension"):
                            if ctx == "extension":
                                X, y = np.vstack([Xtr, Xf]), np.concatenate([ytr, yf])
                                w = np.concatenate([wtr, np.ones(len(yf), "float32")])
                            else:
                                X, y, w = Xtr, ytr, wtr
                            t0 = time.time()
                            sc = MinMax().fit(X)
                            key = (name, min(k, 3)) if ctx == "source" else None
                            m = source.get(key) or base_model(name, 6 if k > 2 else 2, seed).fit(sc(X), lab(y), w)
                            if key:
                                source[key] = m
                            tests = [("extension", Xm, ym, w_mt)] if ctx == "extension" else \
                                [("baseline", Xte, yte, wte), ("generalization", Xm, ym, w_mt)]
                            rows = []
                            for cname, XX, yy, ww in tests:
                                r, _ = metrics(lab(yy), m.predict_proba(sc(XX)), ww, 6 if k > 2 else 2)
                                rows.append(dict(exp=exp, protocol=protocol, classes=k, model=name,
                                                 context=cname, seed=seed, n_few=len(few),
                                                 **{c: r[c] for c in ("accuracy", "precision", "recall", "f1",
                                                                      "auc", "benign_fpr", "missed_attack")}))
                                print(exp, protocol, k, name, cname, seed, f"F1={r['f1']:.4f} AUC={r['auc']:.4f}"
                                      f" {time.time() - t0:.0f}s", flush=True)
                            append_csv(f"{a.out}/reproduction_cross_domain.csv", rows)


if __name__ == "__main__":
    main()
