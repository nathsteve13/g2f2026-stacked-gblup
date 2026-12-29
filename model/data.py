"""Read yield, weather and field places into arrays."""
import csv
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from .dna import clean_name, line_and_tester
from .paths import META_TEST, META_TRAIN, TEMPLATE, WEATHER_TEST, WEATHER_TRAIN, WORK, YIELD_FILE

TRAITS = [
    "Yield_Mg_ha", "Silk_DAP_days", "Pollen_DAP_days", "Plant_Height_cm", "Ear_Height_cm",
    "Grain_Moisture", "Twt_kg_m3", "Stand_Count_plants", "Root_Lodging_plants", "Stalk_Lodging_plants",
]
WEATHER = [
    "T2M", "T2M_MIN", "T2M_MAX", "PS", "RH2M", "T2MDEW", "T2MWET", "WS2M", "QV2M",
    "GWETTOP", "GWETROOT", "GWETPROF", "PRECTOTCORR",
]
MONTHS = range(4, 10)
TEST_YEAR = 2026


def rows_of(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        yield from csv.reader(f)


def read_plots(last_year):
    """sum and number of plots for every hybrid in every field"""
    rows = rows_of(YIELD_FILE)
    head = next(rows)
    cy, ce, ch = (head.index(c) for c in ("Year", "Env", "Hybrid"))
    ct = [head.index(t) for t in TRAITS]
    out = defaultdict(lambda: np.zeros((len(TRAITS), 2)))
    for r in rows:
        year = int(float(r[cy]))
        if year >= TEST_YEAR:
            raise ValueError("the training file has yield of the test year, wrong file")
        if year > last_year:
            continue
        s = out[(year, r[ce], clean_name(r[ch]))]
        for k, c in enumerate(ct):
            v = r[c].strip()
            if v and v.upper() not in ("NA", "NAN"):
                s[k] += float(v), 1
    return out


def read_weather(path, last_year):
    """mean of each weather value per month, April to September"""
    rows = rows_of(path)
    head = [h.strip() for h in next(rows)]
    ce, cd = head.index("Env"), head.index("Date")
    cv = [head.index(v) for v in WEATHER]
    days = defaultdict(list)
    for r in rows:
        month = int(r[cd][4:6])
        if int(r[cd][:4]) <= last_year and month in MONTHS:
            days[(r[ce].strip(), month)].append([float(r[c]) for c in cv])
    envs = {e for e, _ in days}
    return {e: np.stack([np.mean(days[(e, m)], 0) for m in MONTHS], 1).ravel() for e in envs}


def read_places(envs, last_year):
    """latitude of the fields. no number -> same site in another year -> same state"""
    lat = dict.fromkeys(envs, np.nan)
    for path in [META_TRAIN] + ([META_TEST] if last_year >= TEST_YEAR else []):
        rows = rows_of(path)
        head = next(rows)
        ce = head.index("Env")
        cols = [k for k, c in enumerate(head) if c.startswith(("Latitude_of", "Weather_Station_Lat"))]
        lons = [k for k, c in enumerate(head) if c.startswith(("Longitude_of", "Weather_Station_Lon"))]
        for r in rows:
            if r[ce] in lat:
                a, b = first_number(r, cols), first_number(r, lons)
                lat[r[ce]] = a if not np.isnan(b) else np.nan
    lat = np.array([lat[e] for e in envs])
    site = np.array([e.rsplit("_", 1)[0] for e in envs])
    state = np.array([e[:2] for e in envs])
    for group in (site, state):
        for g in np.unique(group):
            m = group == g
            if np.isnan(lat[m]).any() and not np.isnan(lat[m]).all():
                lat[m & np.isnan(lat)] = np.nanmedian(lat[m])
    return lat


def first_number(row, cols):
    for c in cols:
        try:
            v = float(row[c])
        except ValueError:
            continue
        if abs(v) > 5:
            return v
    return np.nan


def load(last_year):
    """everything up to last_year. yield after last_year is never read"""
    plots = read_plots(last_year)
    keys = sorted(plots)
    table = np.array([plots[k] for k in keys])
    if last_year >= TEST_YEAR:
        rows = rows_of(TEMPLATE)
        next(rows)
        test = sorted({(TEST_YEAR, r[0].strip(), clean_name(r[1])) for r in rows})
        keys += test
        table = np.concatenate([table, np.zeros((len(test), len(TRAITS), 2))])

    dna = np.load(WORK / "dna.npz")
    panel = [str(h) for h in dna["hybrids"]]
    known = set(panel)
    hybrids = panel + sorted({k[2] for k in keys} - known)
    side = line_and_tester(hybrids, panel)
    parents = sorted({p for s in side.values() for p in s})
    hid = {h: k for k, h in enumerate(hybrids)}
    pid = {p: k for k, p in enumerate(parents)}
    envs = sorted({k[1] for k in keys})
    eid = {e: k for k, e in enumerate(envs)}

    weather = read_weather(WEATHER_TRAIN, last_year)
    if last_year >= TEST_YEAR:
        weather.update(read_weather(WEATHER_TEST, last_year))
    none = np.full(len(WEATHER) * len(MONTHS), np.nan)
    parent_dna = np.full((len(parents), dna["parent_dna"].shape[1]), np.nan)
    parent_dna[[pid[str(p)] for p in dna["parents"]]] = dna["parent_dna"]

    count = table[:, :, 1]
    d = SimpleNamespace(
        year=np.array([k[0] for k in keys]),
        env=np.array([eid[k[1]] for k in keys]),
        hyb=np.array([hid[k[2]] for k in keys]),
        mean=np.where(count > 0, table[:, :, 0] / np.maximum(count, 1), np.nan),
        plots=count,
        envs=np.array(envs),
        hybrids=np.array(hybrids),
        parent=np.array([[pid[p] for p in side[h]] if h in side else [-1, -1] for h in hybrids]),
        parents=parents,
        parent_dna=parent_dna,
        weather=np.array([weather.get(e, none) for e in envs]),
        lat=read_places(envs, last_year),
        raw_kernel=np.load(WORK / "kernel.npy"),
    )
    return finish(d)


def finish(d):
    d.n_dna = len(d.raw_kernel)  # hybrids with DNA always come first
    d.n = len(d.hybrids)
    d.yld = d.mean[:, 0]
    d.has_yield = ~np.isnan(d.yld)
    d.site = np.array([e.rsplit("_", 1)[0] for e in d.envs])
    d.state = np.array([e[:2] for e in d.envs])
    d.env_year = np.array([int(e.rsplit("_", 1)[1]) for e in d.envs])
    d.parent_table = np.zeros((d.n, d.parent.max() + 1), np.float32)
    ok = np.flatnonzero(d.parent[:, 0] >= 0)
    for k in (0, 1):
        d.parent_table[ok, d.parent[ok, k]] += 1
    return d


def to_predict(d, year):
    """rows of one year with DNA (and with yield, except the real test year)"""
    return np.flatnonzero((d.year == year) & (d.hyb < d.n_dna) & (d.has_yield | (year == TEST_YEAR)))


def per_field(values, env):
    """mean 0 and sd 1 inside each field"""
    x = np.nan_to_num(np.asarray(values, float))
    flat = x.ndim == 1
    x = x[:, None] if flat else x
    _, j = np.unique(env, return_inverse=True)
    n = np.bincount(j)
    out = np.empty_like(x)
    for k in range(x.shape[1]):
        v = x[:, k] - (np.bincount(j, x[:, k]) / n)[j]
        sd = np.sqrt(np.bincount(j, v * v) / n)[j]
        out[:, k] = np.where(sd > 1e-9, v / np.maximum(sd, 1e-9), 0)
    return out[:, 0] if flat else out


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    s = np.sqrt((a * a).sum() * (b * b).sum())
    return (a * b).sum() / s if s > 1e-12 else 0.0
