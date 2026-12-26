"""Train on 2014-2025 and write the 2026 file in Mg/ha."""
import csv
from collections import defaultdict

import numpy as np

from .data import TEST_YEAR, load, rows_of
from .dna import clean_name
from .download import check_files
from .paths import RESULTS, TEMPLATE, WORK
from .score import forecast

SHRINK = 0.5  # one number for all fields, so the score doesn't change. it only keeps bad hybrids above 0


def site_levels(d):
    """usual mean and spread of yield for each site"""
    past = defaultdict(list)
    for e in np.unique(d.env[d.has_yield]):
        y = d.yld[(d.env == e) & d.has_yield]
        if len(y) > 1 and y.std() > 0:
            past[d.site[e]].append((d.env_year[e], y.mean(), y.std()))
    everything = np.mean([r[1:] for v in past.values() for r in v], 0)
    enough = {s: np.mean([r[1:] for r in v], 0) for s, v in past.items() if len({r[0] for r in v}) >= 3}
    return enough, everything


def predict():
    check_files()
    d = load(TEST_YEAR)
    r, out, _ = forecast(d, TEST_YEAR, WORK / "fits")
    levels, usual = site_levels(d)
    RESULTS.mkdir(exist_ok=True)
    rows = rows_of(TEMPLATE)
    head = next(rows)
    template = [(t[0], t[1]) for t in rows]
    value = {}
    for k, p in zip(r, out["stacked GBLUP"]):
        m, s = levels.get(d.site[d.env[k]], usual)
        value[(d.envs[d.env[k]], d.hybrids[d.hyb[k]])] = m + SHRINK * s * p
    got = [value[(e.strip(), clean_name(h))] for e, h in template]
    assert np.isfinite(got).all() and 0 < min(got) and max(got) <= 25
    for field in {e for e, _ in template}:
        assert len({v for (e, _), v in zip(template, got) if e == field}) > 1
    with open(RESULTS / "stacked_gblup_2026.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows([e, h, f"{v:.6f}"] for (e, h), v in zip(template, got))
    print(f"stacked_gblup_2026.csv: {len(got)} rows, {min(got):.2f} to {max(got):.2f} Mg/ha")
