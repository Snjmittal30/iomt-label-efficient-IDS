# Label-efficient adaptation of intrusion detection from IoT to IoMT

Code and results for the paper "Label-Efficient Adaptation of Intrusion Detection from IoT to Medical IoT Networks".

Reproduces Doménech et al., "Evaluating and enhancing intrusion detection systems in IoMT: The importance of
domain-specific datasets" (Internet of Things 32, 101631, 2025) on CICIoT2023 and CICIoMT2024, and compares it
with a method that spends the same 0.1% label budget through active queries.

## Main result (macro F1, 6 classes, 0.1% labelled IoMT rows, 5 seeds)

| Method | Random split | Official (later) test files |
|---|---|---|
| Base paper, best model (RF, IoT + random 0.1%), reproduced | 0.851 | 0.838 |
| Proposed | 0.971 | 0.942 |
| RF trained on the full training portion, reproduced | 0.972 | 0.935 |

The gain comes from training on target labels only and from active label selection. The two-level decision and the
source knowledge add no reliable gain (see the ablation in the paper).

## Layout

- `src/build_cache.py` converts the CSV files to float32 caches (flood rows subsampled, with weights)
- `src/reproduce_cross_domain.py` base paper, experiments 1 to 3
- `src/reproduce_iomt_only.py` base paper, IoMT-specific models with undersampling and SMOTE
- `src/evaluate_proposed.py` proposed method, equal-budget comparison, ablation, budget curve
- `src/analyse.py`, `src/make_tables.py` statistics, figures, LaTeX tables
- `results/` result CSVs, LaTeX tables and figures

## Running

Python 3.10, `pip install -r requirements.txt`. The datasets are not included; obtain CICIoT2023 and CICIoMT2024 from the
Canadian Institute for Cybersecurity. They are expected as `DATA/ciciomt2023/Merged*.csv`
(this folder holds CICIoT2023), `DATA/CICIOMT2024_WiFI_and_MQTTattacksCSVtrain/` and
`DATA/CICIOMT2024_WiFIandMQTTattacksCSVtest/`.

```
python src/build_cache.py --data DATA --out CACHE --part iomt --jobs 2
python src/build_cache.py --data DATA --out CACHE --part iot --jobs 4
python src/reproduce_iomt_only.py --cache CACHE --out results --models DT RF XGB
python src/reproduce_iomt_only.py --cache CACHE --out results --models FNN --cap 30000 --test-cap 60000
python src/reproduce_cross_domain.py --cache CACHE --out results --models DT RF XGB --cap 100000 --test-cap 60000
python src/reproduce_cross_domain.py --cache CACHE --out results --models FNN --cap 30000 --test-cap 60000
python src/evaluate_proposed.py --cache CACHE --out results --save-preds PREDS
python src/evaluate_proposed.py --cache CACHE --out results --name weighted_random --weighted-random
python src/evaluate_proposed.py --cache CACHE --out results --name budget_curve --core-only --exp exp23 --protocols official --seeds 1 2 3 --budget 0.0001 0.0003 0.003 0.01 --cap 60000
python src/analyse.py --results results --preds PREDS
python src/make_tables.py --results results --out results/tables
```

`PREDS` must exist before the run. `results/budget_curve_all.csv` is `budget_curve.csv` plus the 0.1% rows
(seeds 1 to 3, official split, experiment 2/3) of `proposed_vs_base.csv`.

## Caveats

- The current CICIoT2023 release shares 39 features with CICIoMT2024; the base paper used 44 from an earlier release.
- Several shared features (IAT, Number, Variance, flag counts) differ in meaning between the two datasets.
- The official test files used here contain no TCP/IP DDoS SYN flood file.

## Licence

The code is released under the MIT licence (see `LICENSE`).
