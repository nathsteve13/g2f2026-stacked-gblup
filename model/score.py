"""Test the model on old years. Each year is forecast with only the years before it."""
import csv

import numpy as np

from .data import corr, load, per_field, to_predict
from .paths import RESULTS, WORK
from .small_models import small_models
from .stacked import stacked

YEARS = [2020, 2021, 2022, 2023, 2024]
KINDS = ["seen", "both parents seen", "one parent seen"]


def forecast(d, year, cache=None):
    main, _, kind = stacked(d, year, cache)
    small, members = small_models(d, year)
    r = to_predict(d, year)
    out = {
        "stacked GBLUP": per_field(main + small, d.env[r]),
        "only main part": main,
        "only small models": small,
        "simple DNA model": members["simple"],
    }
    return r, out, kind


def score(d, r, p, few=2):
    """correlation inside each field, then the plain mean over fields (same as the competition)"""
    e = d.env[r]
    s = [corr(p[e == k], d.yld[r[e == k]]) for k in np.unique(e) if (e == k).sum() >= few]
    return np.mean(s) if s else np.nan


def test_year(d, year):
    r, out, kind = forecast(d, year, WORK / "fits")
    everyone = np.flatnonzero((d.year == year) & d.has_yield)
    lines = []
    for name, p in out.items():
        full = np.zeros(len(everyone))  # hybrids without DNA get the field average
        full[np.searchsorted(everyone, r)] = p
        by_kind = [score(d, r[kind == k], p[kind == k], 20) for k in range(3)]
        lines.append([year, name, score(d, everyone, full), *by_kind])
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"score_{year}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "model", "all", *KINDS])
        w.writerows(lines)
    names = np.array([d.envs[d.env[r]], d.hybrids[d.hyb[r]]])
    np.savez(RESULTS / f"forecast_{year}.npz", env=names[0], hybrid=names[1], real=d.yld[r], **out)
    for l in lines:
        print(f"{l[0]}  {l[1]:18s} {l[2]:.3f}", flush=True)


def evaluate(years):
    d = load(max(YEARS))  # 2025 is never opened here
    for y in years:
        test_year(d, y)
    show()


def show():
    table = {}
    for y in YEARS:
        path = RESULTS / f"score_{y}.csv"
        if path.exists():
            for row in csv.DictReader(open(path)):
                table.setdefault(row["model"], {})[y] = float(row["all"])
    years = sorted(next(iter(table.values())))
    print("\nmodel".ljust(20), *(f"{y:>6}" for y in years), "  mean")
    for name, s in table.items():
        print(name.ljust(19), *(f"{s[y]:6.3f}" for y in years), f"{np.mean(list(s.values())):6.3f}")
