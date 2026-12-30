"""Tables (mean and sd over seeds), paired block bootstrap and figures from the result CSVs."""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "pdf.fonttype": 42})
PROP, REF = "Proposed", "Base RF (IoT + random)"


def macro_f1(cm):
    tp = np.einsum("...ii->...i", cm)
    sup, prd = cm.sum(-1), cm.sum(-2)
    f = 2 * tp / np.maximum(sup + prd, 1e-12)
    return (f * (sup > 0)).sum(-1) / (sup > 0).sum(-1)


def bootstrap(path, a, b, block=200, B=1000):
    """Paired bootstrap over blocks of `block` consecutive rows of one capture, stratified by class."""
    z = np.load(path)
    y, w = z["y"].astype(int), z["w"]
    key = z["grp"].astype("int64") * 10_000_000 + z["pos"] // block
    _, g = np.unique(key, return_inverse=True)
    n = g.max() + 1
    cms = []
    for m in (a, b):
        c = np.zeros((n, 36))
        np.add.at(c, (g, y * 6 + z[m]), w)
        cms.append(c)
    cls = np.zeros(n, int)
    cls[g] = y
    rng, d = np.random.default_rng(0), []
    strata = [np.flatnonzero(cls == c) for c in np.unique(cls)]
    for _ in range(B // 50):
        W = np.zeros((50, n), "float64")
        for idx in strata:
            W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), 50)
        fa, fb = (macro_f1((W @ c).reshape(-1, 6, 6)) for c in cms)
        d.extend(fa - fb)
    point = macro_f1(cms[0].sum(0).reshape(6, 6)) - macro_f1(cms[1].sum(0).reshape(6, 6))
    return point, *np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--preds", required=True)
    a = ap.parse_args()
    R, F = a.results, f"{a.results}/figures"
    os.makedirs(F, exist_ok=True)
    cols = ["f1", "f1_1", "auc", "accuracy", "precision", "recall", "benign_fpr", "missed_attack"]
    d = pd.read_csv(f"{R}/proposed_vs_base.csv")
    t = d.groupby(["exp", "protocol", "classes", "method"])[cols].agg(["mean", "std"])
    t.columns = ["_".join(c) for c in t.columns]
    t.round(5).to_csv(f"{R}/table_proposed_vs_base.csv")
    print(t[["f1_mean", "f1_std", "f1_1_mean", "auc_mean", "benign_fpr_mean", "missed_attack_mean"]].round(4).to_string())

    rows = []
    for p in sorted(glob.glob(f"{a.preds}/*.npz")):
        exp, protocol, seed = os.path.basename(p)[:-4].split("_")
        for other in (REF, "Active labels, RF", "Random labels, boosted"):
            m, lo, hi = bootstrap(p, PROP, other)
            rows.append(dict(exp=exp, protocol=protocol, seed=seed, versus=other, diff=m, lo=lo, hi=hi))
    b = pd.DataFrame(rows)
    b.round(5).to_csv(f"{R}/bootstrap.csv", index=False)
    print(b.round(4).to_string())

    # figure: per-class F1 under the official split
    q = d[(d.exp == "exp23") & (d.protocol == "official") & (d.classes == 6)]
    names = ["Benign", "ARP spoof.", "Recon", "DDoS", "DoS", "MQTT"]
    fig, ax = plt.subplots(figsize=(4.8, 2.5))
    for j, (m, lab, col) in enumerate(((REF, "Base paper: RF, IoT + random labels", ORANGE), (PROP, "Proposed, same label budget", BLUE))):
        v = q[q.method == m][[f"f1_{k}" for k in range(6)]]
        ax.bar(np.arange(6) + (j - .5) * .38, v.mean(), .34, color=col, label=lab, yerr=v.std(),
               error_kw=dict(lw=.8, ecolor=INK))
        for k in range(6):
            ax.text(k + (j - .5) * .38, v.mean().iloc[k] + v.std().iloc[k] + .015, f"{v.mean().iloc[k]:.2f}",
                    ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(6), names); ax.set_ylim(0, 1.1); ax.set_ylabel("F1-score")
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    fig.savefig(f"{F}/per_class.pdf", bbox_inches="tight"); fig.savefig(f"{F}/per_class.png", dpi=200, bbox_inches="tight")

    if os.path.exists(f"{R}/budget_curve_all.csv"):
        c = pd.read_csv(f"{R}/budget_curve_all.csv")
        c = c[(c.classes == 6) & (c.protocol == "official")]
        print(c.groupby(["budget", "method"])[["n_labels", "f1", "f1_1", "benign_fpr"]].mean().round(4).to_string())
        fig, ax = plt.subplots(figsize=(4.8, 2.6))
        for m, lab, col, mk in ((PROP, "Proposed", BLUE, "o"), (REF, "Base RF", ORANGE, "s"),
                                ("Base XGB (IoT + random)", "Base XGB", AQUA, "^")):
            g = c[c.method == m].groupby("budget")
            x, y, s = g.n_labels.mean(), g.f1.mean(), g.f1.std()
            ax.errorbar(x, y, yerr=s, color=col, marker=mk, ms=5, lw=1.6, capsize=2, label=lab)
        ax.set_xscale("log"); ax.set_xlabel("Labelled CICIoMT2024 rows (log scale)"); ax.set_ylabel("Macro F1 (6 classes)")
        ax.grid(axis="y", lw=.4, color="#dddddd"); ax.legend(frameon=False, fontsize=8)
        fig.savefig(f"{F}/budget.pdf", bbox_inches="tight"); fig.savefig(f"{F}/budget.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
