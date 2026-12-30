"""Proposed budgeted target adaptation versus the base paper's extension strategy.

Every method gets the SAME number of labelled CICIoMT2024 rows (default 0.1% of the domain) and is
scored on the SAME test rows, which are set aside before any row is sampled or queried.
  random  : 20% random hold-out of the pooled rows; the label pool is the other 80%.
  official: label pool = official training files; test = official, chronologically later, test files.
"""
import argparse
import time

import lightgbm as lgb
import numpy as np

from common import (N_JOBS, Domain, MinMax, Wrapped, append_csv, base_model, cap_per_class, metrics,
                    natural_fraction)

FLAGS, PROTO = list(range(4, 11)), [15, 16, 17, 22, 23, 24, 25, 26, 27]


def harmonise(X):
    """Quantities whose definition agrees in both releases: flag and protocol fractions, TTL/protocol,
    log rate and log packet-size statistics. Drops IAT, Number, Variance, counts and Header_Length."""
    lg = lambda a: np.log1p(np.maximum(a, 0))
    return np.hstack([X[:, FLAGS], X[:, PROTO], X[:, 1:3], lg(X[:, 3:4]), lg(X[:, 31:35]),
                      X[:, 34:35] / np.maximum(X[:, 33:34], 1), lg(X[:, 32:33] - X[:, 31:32])]).astype("float32")


def booster(k, seed, n=200, w=None):
    return Wrapped(lgb.LGBMClassifier(n_estimators=n, learning_rate=0.07, num_leaves=15, min_child_samples=3,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                      n_jobs=N_JOBS, random_state=seed, verbose=-1), k)


def fit(m, X, y, w=None):
    return m.fit(X, y, np.ones(len(y), "float32") if w is None else w)


def sqrt_weights(y):
    """Square-root inverse-frequency class weights (Noura and Salman)."""
    c = np.bincount(y)
    return np.sqrt(len(y) / (len(c) * np.maximum(c, 1)))[y].astype("float32")


def query(d, first, stream, budget, seed, rounds=8, init=0.25, pool_mult=3):
    """Budgeted margin sampling. `first` are the randomly labelled rows (a share `init` of the budget is
    used), `stream` unlabelled rows. Returns the row ids whose labels were bought (exactly `budget`)."""
    rng = np.random.default_rng(seed)
    lab = rng.choice(first, int(init * budget), replace=False)
    XU, free = d.take(stream), np.ones(len(stream), bool)
    for r in range(rounds):
        q = (budget - len(lab)) // (rounds - r)
        p = np.sort(fit(booster(6, seed, 60), d.take(lab), d.y[lab]).predict_proba(XU), 1)
        margin = np.where(free, p[:, -1] - p[:, -2], 9)
        k = rng.choice(np.argpartition(margin, q * pool_mult)[:q * pool_mult], q, replace=False)
        free[k] = False
        lab = np.r_[lab, stream[k]]
    return lab


def hierarchical(X, y, Xt, seed, weighted=False):
    a, b = y > 0, (y > 0).astype(int)
    wr, wc = (sqrt_weights(b), sqrt_weights(y[a])) if weighted else (None, None)
    root = fit(booster(2, seed), X, b, wr).predict_proba(Xt)
    return np.hstack([root[:, :1], fit(booster(6, seed), X[a], y[a], wc).predict_proba(Xt)[:, 1:] * root[:, 1:]])


def setup(d, protocol, max_class, test_cap, rng):
    ok = np.flatnonzero(d.y <= max_class)
    if protocol == "random":
        ok = rng.permutation(ok)
        pool, te = np.sort(ok[len(ok) // 5:]), ok[:len(ok) // 5]
    else:
        pool, te = ok[d.tag[ok] == 0], ok[d.tag[ok] == 1]
    te, w = cap_per_class(d.y, d.w, te, test_cap, rng)
    return pool, te, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--budget", type=float, nargs="+", default=[0.001])
    ap.add_argument("--exp", nargs="+", default=["exp1", "exp23"])
    ap.add_argument("--protocols", nargs="+", default=["random", "official"])
    ap.add_argument("--stream", type=float, default=0.08, help="share of the pool seen unlabelled")
    ap.add_argument("--cap", type=int, default=150_000)
    ap.add_argument("--test-cap", type=int, default=60_000)
    ap.add_argument("--core-only", action="store_true", help="only base RF/XGB and proposed (budget curve)")
    ap.add_argument("--weighted-random", action="store_true",
                    help="only the class-weighted random-label ablations (same rows as the main run)")
    ap.add_argument("--name", default="proposed_vs_base")
    ap.add_argument("--save-preds", default="")
    a = ap.parse_args()
    iot, mt = Domain(a.cache, "iot"), Domain(a.cache, "mt_train", "mt_test")
    for seed in a.seeds:
        rng = np.random.default_rng(500 + seed)
        si, sw = cap_per_class(iot.y, iot.w, rng.permutation(len(iot.y))[:int(0.8 * len(iot.y))], a.cap, rng)
        Xs, ys = iot.take(si), iot.y[si]
        src = fit(booster(5, seed, 100), harmonise(Xs), ys, np.sqrt(sw))
        for exp in a.exp:
            mc = 4 if exp == "exp1" else 5
            for protocol in a.protocols:
                pool, te, w = setup(mt, protocol, mc, a.test_cap, rng)
                Xt, yt = mt.take(te), mt.y[te]
                total = mt.w[mt.y <= mc].sum()
                for b in a.budget:
                    rand = natural_fraction(mt.w, pool, b * total / mt.w[pool].sum(), rng)
                    budget = len(rand)
                    stream = np.setdiff1d(natural_fraction(mt.w, pool, a.stream, rng), rand)
                    Xr, yr = mt.take(rand), mt.y[rand]
                    probs, secs = {}, {}

                    def run(name, f):
                        t = time.time()
                        probs[name] = f().astype("float32")
                        secs[name] = time.time() - t

                    def base(m, X, y, ww):
                        sc = MinMax().fit(X)
                        return base_model(m, 6, seed).fit(sc(X), y, ww).predict_proba(sc(Xt))

                    one = np.ones(budget, "float32")
                    mix = np.vstack([Xs, Xr]), np.r_[ys, yr], np.r_[sw, one].astype("float32")
                    if a.weighted_random:
                        z = lambda X: np.hstack([X, harmonise(X), src.predict_proba(harmonise(X))])
                        run("Random labels, boosted, weighted", lambda: fit(booster(6, seed), Xr, yr, sqrt_weights(yr)).predict_proba(Xt))
                        run("Proposed w/o active, weighted", lambda: hierarchical(z(Xr), yr, z(Xt), seed, True))
                    else:
                        for m in (["RF", "XGB"] if a.core_only else ["DT", "RF", "XGB"]):
                            run(f"Base {m} (IoT + random)", lambda: base(m, *mix))
                        t = time.time()
                        lab = query(mt, rand, stream, budget, seed)
                        tq = time.time() - t
                        Xa, ya = mt.take(lab), mt.y[lab]
                        z = lambda X: np.hstack([X, harmonise(X), src.predict_proba(harmonise(X))])
                        Za, Zt = z(Xa), z(Xt)
                        run("Proposed", lambda: hierarchical(Za, ya, Zt, seed))
                        secs["Proposed"] += tq
                        if not a.core_only:
                            run("Proposed w/o active queries", lambda: hierarchical(z(Xr), yr, Zt, seed))
                            run("Proposed w/o two-level", lambda: fit(booster(6, seed), Za, ya).predict_proba(Zt))
                            run("Proposed w/o source knowledge", lambda: hierarchical(Xa, ya, Xt, seed))
                            run("Active boosting only", lambda: fit(booster(6, seed), Xa, ya).predict_proba(Xt))
                            run("Random labels, RF", lambda: base("RF", Xr, yr, one))
                            run("Random labels, boosted", lambda: fit(booster(6, seed), Xr, yr).predict_proba(Xt))
                            run("Active labels, RF", lambda: base("RF", Xa, ya, one))
                            run("Active labels, IoT + RF", lambda: base(
                                "RF", np.vstack([Xs, Xa]), np.r_[ys, ya], np.r_[sw, one].astype("float32")))
                            run("Zero labels, harmonised source", lambda: np.pad(src.predict_proba(harmonise(Xt)), ((0, 0), (0, 1))))
                    rows = []
                    for n, P in probs.items():
                        for k in (mc + 1, 2):
                            if k == 2:
                                r, _ = metrics((yt > 0).astype(int), np.c_[P[:, 0], P[:, 1:].sum(1)], w, 2)
                            else:
                                r, _ = metrics(yt, P, w, 6)
                            rows.append(dict(exp=exp, protocol=protocol, budget=b, n_labels=budget, classes=k,
                                             method=n, seed=seed, seconds=round(secs[n], 1), **r))
                        if k == 2:
                            q = [x for x in rows if x["method"] == n]
                            print(exp, protocol, b, seed, f"{n:32s} F1={q[0]['f1']:.4f} ARP={q[0]['f1_1']:.3f} "
                                  f"bin={q[1]['f1']:.4f} fpr={q[1]['benign_fpr']:.4f}", flush=True)
                    append_csv(f"{a.out}/{a.name}.csv", rows)
                    if a.save_preds:
                        np.savez_compressed(f"{a.save_preds}/{exp}_{protocol}_{seed}.npz", y=yt, w=w, grp=mt.grp[te],
                                            pos=mt.pos[te], **{n.replace("/", "_"): P.argmax(1).astype("int8")
                                                               for n, P in probs.items()})


if __name__ == "__main__":
    main()
