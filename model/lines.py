"""Two extra pieces of knowledge about the parent lines: DNA groups, and how well a line did in other public trials."""
import csv

import numpy as np
import scipy.cluster.hierarchy as ch
from scipy.spatial.distance import squareform

from .dna import clean_name
from .paths import ROOT

GROUPS = 12
TWINS = 0.14  # lines closer than this count as one line when we make the groups
SOURCES = ["testcross", "patent", "inbred"]
VALUES = ROOT / "outside" / "line_values.csv"
GUESSES = ROOT / "outside" / "dna_guess.txt"


def line_groups(d, groups=GROUPS):
    """put the lines in groups by DNA only. -1 = no DNA"""
    x = d.parent_dna
    x = np.where(np.isnan(x), np.nanmean(x, 0), x) / np.nanmax(x)
    have = np.flatnonzero(~np.isnan(d.parent_dna).any(1))
    s = (x**2).sum(1)
    far = (np.maximum(s[:, None] + s[None] - 2 * x @ x.T, 0) / x.shape[1])[np.ix_(have, have)]
    far = (far + far.T) / 2
    np.fill_diagonal(far, 0)
    twin = ch.fcluster(ch.linkage(squareform(far, checks=False), "average"), TWINS, "distance")
    middle = []
    for t in range(1, twin.max() + 1):
        m = np.flatnonzero(twin == t)
        middle.append(m[far[np.ix_(m, m)].mean(0).argmin()])
    tree = ch.linkage(squareform(np.sqrt(far[np.ix_(middle, middle)]), checks=False), "ward")
    out = np.full(len(x), -1)
    out[have] = ch.fcluster(tree, groups, "maxclust")[twin - 1] - 1
    return out


def group_table(d, groups=GROUPS):
    """one row per hybrid: the groups of its two parents"""
    g = line_groups(d, groups)
    out = np.zeros((d.n, groups), np.float32)
    k = np.arange(d.n_dna)
    for side in (0, 1):
        np.add.at(out, (k, g[d.parent[:d.n_dna, side]]), 1)
    return out / np.float32(np.sqrt(2))


def read_line_values(d):
    """mean of the public sources for each line. lines without a source get a guess from DNA. always between -1 and 1"""
    have = np.flatnonzero(~np.isnan(d.parent_dna).any(1))
    guess = np.loadtxt(GUESSES)
    if len(guess) != len(have):
        raise ValueError("outside/dna_guess.txt was made for other DNA files")
    out = np.zeros(len(d.parents))
    out[have] = guess
    where = {d.parents[k]: k for k in have}
    with open(VALUES, newline="") as f:
        for row in csv.DictReader(f):
            k = where.get(clean_name(row["line"]))
            if k is not None:
                out[k] = np.mean([float(row[s]) for s in SOURCES if row[s]])
    return np.clip(out, -1, 1)


def hybrid_value(d, value):
    """mean of the two parents, mean 0 and sd 1 over the hybrids with DNA"""
    ok = d.parent[:, 0] >= 0
    v = np.where(ok, value[d.parent].mean(1), 0.0)
    known = v[: d.n_dna]
    v[d.n_dna :] = known.mean()
    return ((v - known.mean()) / known.std()).astype(np.float32)[:, None]
