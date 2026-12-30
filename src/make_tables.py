"""Write the LaTeX result tables of the paper directly from the result CSVs."""
import argparse
import os

import pandas as pd

# Published macro F1 of the base paper: (experiment, classes, context) -> DT, RF, XGB, FNN
PUB = {("exp1", 5, "baseline"): (.9344, .9429, .9419, .8595), ("exp1", 5, "generalization"): (.4370, .3889, .3749, .5491),
       ("exp1", 2, "baseline"): (.9733, .9773, .9762, .9499), ("exp1", 2, "generalization"): (.6482, .7147, .5523, .9491),
       ("exp23", 6, "generalization"): (.3541, .2742, .2905, .4122), ("exp23", 6, "extension"): (.8338, .8540, .8015, .5289),
       ("exp23", 2, "generalization"): (.6473, .7137, .5526, .9272), ("exp23", 2, "extension"): (.9500, .9515, .9429, .9298)}
MODELS = ["DT", "RF", "XGB", "FNN"]


def f3(v):
    return f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.3f}"


def pm(g):
    return f"{f3(g.mean())} $\\pm$ {f3(g.std())}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    save = lambda n, rows: open(f"{a.out}/{n}.tex", "w", encoding="utf-8").write("\n".join(rows) + "\n")
    d = pd.read_csv(f"{a.results}/reproduction_cross_domain.csv")
    d = d[d.protocol == "random"]
    rows = []
    for (exp, k, ctx), pub in PUB.items():
        q = d[(d.exp == exp) & (d.classes == k) & (d.context == ctx)]
        ours = [f3(q[q.model == m].f1.mean()) for m in MODELS]
        rows.append(f"{'1' if exp == 'exp1' else '2/3'} & {k} & {ctx.capitalize()} & "
                    + " & ".join(f"{f3(p)} & {o}" for p, o in zip(pub, ours)) + r" \\")
    save("cross", rows)

    d = pd.read_csv(f"{a.results}/reproduction_iomt_only.csv")
    d = d[d.part == "test"]
    rows = []
    for how, lab in (("none", "None"), ("undersampling", "Undersampling"), ("smote", "SMOTE")):
        for m in MODELS:
            q = d[(d.resampling == how) & (d.model == m)]
            r, o = q[q.protocol == "random"], q[q.protocol == "official"]
            rows.append(f"{lab if m == 'DT' else ''} & {m} & {pm(r.f1)} & {f3(r.f1_1.mean())} & {pm(o.f1)} & {f3(o.f1_1.mean())} \\\\")
        rows.append(r"\hline")
    save("iomt", rows)

    d = pd.concat([pd.read_csv(f"{a.results}/proposed_vs_base.csv"), pd.read_csv(f"{a.results}/weighted_random.csv")])

    def block(names, exp, k):
        out = []
        for n, lab in names:
            cells = []
            for pr in ("random", "official"):
                q = d[(d.exp == exp) & (d.classes == k) & (d.protocol == pr) & (d.method == n)]
                b = d[(d.exp == exp) & (d.classes == 2) & (d.protocol == pr) & (d.method == n)]
                assert len(q) == len(b) == 5, (n, exp, pr, len(q))
                cells += [pm(q.f1), f3(q.f1_1.mean()), f3(b.f1.mean()), f"{100 * b.benign_fpr.mean():.1f}"]
            out.append(f"{lab} & " + " & ".join(cells) + r" \\")
        return out

    base = [("Base DT (IoT + random)", "DT, IoT + 0.1\\% (base)"), ("Base RF (IoT + random)", "RF, IoT + 0.1\\% (base)"),
            ("Base XGB (IoT + random)", "XGB, IoT + 0.1\\% (base)"), ("Proposed", "\\textbf{Proposed}")]
    save("main23", block(base, "exp23", 6))
    save("main1", block(base, "exp1", 5))
    save("ablation", block([
        ("Zero labels, harmonised source", "No target labels, harmonised source"),
        ("Base RF (IoT + random)", "RF, IoT + random labels (base)"), ("Random labels, RF", "RF, random labels only"),
        ("Random labels, boosted, weighted", "Boosting, random labels, weighted"),
        ("Active labels, IoT + RF", "RF, IoT + active labels"), ("Active labels, RF", "RF, active labels only"),
        ("Active boosting only", "Boosting, active labels only"),
        ("Proposed w/o two-level", "Proposed without two-level decision"),
        ("Proposed w/o source knowledge", "Proposed without source knowledge"),
        ("Proposed", "\\textbf{Proposed (complete)}")], "exp23", 6))

    b = pd.read_csv(f"{a.results}/budget_curve_all.csv")
    b = b[b.classes == 6]
    rows = []
    for x, g in b.groupby("budget"):
        rows.append(f"{100 * x:g}\\% & {g.n_labels.mean():,.0f} & " + " & ".join(
            pm(g[g.method == m].f1) for m in ("Base RF (IoT + random)", "Base XGB (IoT + random)", "Proposed")) + r" \\")
    save("budget", rows)


if __name__ == "__main__":
    main()
