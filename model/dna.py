"""DNA files -> how similar every two hybrids are, and the DNA of every parent."""
import gzip
from collections import Counter

import numpy as np

from .paths import DNA_BIG, DNA_SMALL, WORK

MAX_MISSING = 0.10
MIN_MAF = 0.03
# drop a marker when it says almost the same as one we already keep (same idea as Lopez-Cruz et al. 2023)
MAX_R2 = 0.85
WINDOW = 1_000_000
BLOCK = 2000


def clean_name(name):
    # B/A is the same hybrid as A/B
    name = str(name).strip().upper()
    parts = [p.strip() for p in name.split("/")]
    if len(parts) == 2 and all(parts):
        return "/".join(sorted(parts))
    return name


def parents_of(name):
    parts = name.split("/")
    return tuple(parts) if len(parts) == 2 and all(parts) else None


def read_calls(text, n):
    """0, 1, 2 = number of alt alleles, -1 = missing"""
    if len(text) == 4 * n - 1:
        a = np.frombuffer(text + b"\t", np.uint8).reshape(n, 4)
        if (a[:, 3] == 9).all() and ((a[:, 1] == 47) | (a[:, 1] == 124)).all():
            left, right = a[:, 0], a[:, 2]
            miss = (left == 46) | (right == 46)
            return np.where(miss, -1, left.astype(int) + right - 96).astype(np.int8)
    out = []
    for call in text.split(b"\t"):
        c = call.split(b":")[0].replace(b"|", b"/").split(b"/")
        out.append(-1 if b"." in c else int(c[0]) + int(c[1]))
    if len(out) != n:
        raise ValueError("a line has the wrong number of samples")
    return np.array(out, np.int8)


def read_vcf(path):
    """gives (names, column of each name) first, then blocks of (chrom, pos, calls)"""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rb") as f:
        for line in f:
            if line.startswith(b"#CHROM"):
                break
        names = [clean_name(s.decode()) for s in line.rstrip().split(b"\t")[9:]]
        yield names
        chrom, pos, calls = [], [], []
        for line in f:
            p = line.rstrip(b"\r\n").split(b"\t", 9)
            if p[4] == b"." or b"," in p[4]:
                continue  # only markers with exactly one alt
            chrom.append(p[0])
            pos.append(int(p[1]))
            calls.append(read_calls(p[9], len(names)))
            if len(pos) == BLOCK:
                yield chrom, np.array(pos), np.array(calls)
                chrom, pos, calls = [], [], []
        if pos:
            yield chrom, np.array(pos), np.array(calls)


def merge_same(calls, names, hybrids):
    """some hybrids have two columns, take the second one only where the first is missing"""
    cols = {}
    for j, h in enumerate(names):
        cols.setdefault(h, []).append(j)
    first = calls[:, [cols[h][0] for h in hybrids]]
    out = first.copy()
    for k, h in enumerate(hybrids):
        for j in cols[h][1:]:
            out[:, k] = np.where(out[:, k] < 0, calls[:, j], out[:, k])
    return first, out


def good_markers(calls):
    seen = calls >= 0
    n = seen.sum(1)
    freq = np.where(seen, calls, 0).sum(1) / np.maximum(2 * n, 1)
    missing = 1 - n / calls.shape[1]
    keep = (missing < MAX_MISSING) & (np.minimum(freq, 1 - freq) > MIN_MAF)
    return keep, freq


def gaussian(gram):
    """similarity = exp(-distance^2 / the middle distance^2)"""
    g = np.diag(gram).copy()
    d = np.maximum(g[:, None] + g[None] - 2 * gram, 0)
    np.fill_diagonal(d, 0)
    mid = np.median(d[np.triu_indices(len(d), 1)])
    d /= -mid
    return np.exp(d, out=d)


def hybrid_similarity():
    reader = read_vcf(DNA_BIG)
    names = next(reader)
    hybrids = sorted(set(names))
    n = len(hybrids)
    gram = np.zeros((n, n))
    kept_z, kept_pos, now = np.empty((512, n)), [], None
    total = kept = 0
    for chrom, pos, calls in reader:
        total += len(pos)
        calls = merge_same(calls, names, hybrids)[1]
        keep, freq = good_markers(calls)
        x = calls[keep] / 2.0
        x = np.where(x < 0, freq[keep][:, None], x)
        x -= x.mean(1, keepdims=True)
        z = x / np.sqrt((x * x).sum(1, keepdims=True))
        use = np.zeros(len(x), bool)
        for k, m in enumerate(np.flatnonzero(keep)):
            if chrom[m] != now:
                now, kept_pos = chrom[m], []
            old = int(np.searchsorted(kept_pos, pos[m] - WINDOW)) if kept_pos else 0
            if old:
                size = len(kept_pos) - old
                kept_z[:size] = kept_z[old : old + size].copy()
                kept_pos = kept_pos[old:]
            size = len(kept_pos)
            if size and ((kept_z[:size] @ z[k]) ** 2 > MAX_R2).any():
                continue
            if size == len(kept_z):
                kept_z = np.concatenate([kept_z, np.empty_like(kept_z)])
            kept_z[size] = z[k]
            kept_pos.append(int(pos[m]))
            use[k] = True
        gram += x[use].T @ x[use]
        kept += int(use.sum())
        print(f"\rmarkers read {total}, kept {kept}", end="", flush=True)
    print()
    return hybrids, gaussian(gram)


def line_and_tester(names, panel):
    """tester = the parent that is used in more hybrids, line = the other one"""
    count = Counter(p for h in panel for p in (parents_of(h) or ()))
    return {h: tuple(sorted(parents_of(h), key=lambda p: (count[p], p))) for h in names if parents_of(h)}


def parent_dna(hybrids):
    """the file only has hybrids, so get the DNA of the parents back from them"""
    reader = read_vcf(DNA_SMALL)
    names = next(reader)
    first, merged = [], []
    for _, _, calls in reader:
        a, b = merge_same(calls, names, hybrids)
        first.append(a)
        merged.append(b)
    keep, _ = good_markers(np.concatenate(merged))
    x = np.concatenate(first)[keep].T / 2.0
    x[x < 0] = np.nan

    side = line_and_tester(hybrids, hybrids)
    parents = sorted({p for s in side.values() for p in s})
    row = {p: k for k, p in enumerate(parents)}
    dna = np.full((len(parents), x.shape[1]), np.nan)
    empty = dna.size + 1
    while np.isnan(dna).sum() < empty:
        empty = np.isnan(dna).sum()
        for i, h in enumerate(hybrids):
            if h not in side:
                continue
            a, b = dna[row[side[h][0]]], dna[row[side[h][1]]]
            same = (x[i] == 0) | (x[i] == 1)
            for p in (a, b):
                fill = same & np.isnan(p)
                p[fill] = x[i][fill]
            for p, other in ((a, b), (b, a)):
                fill = (x[i] == 0.5) & np.isnan(p) & ~np.isnan(other)
                p[fill] = 1 - other[fill]
    seen = ~np.isnan(dna)
    mean = np.where(seen.any(0), np.where(seen, dna, 0).sum(0) / np.maximum(seen.sum(0), 1), np.nanmean(x, 0))
    return parents, np.where(seen, dna, mean)


def prepare():
    WORK.mkdir(exist_ok=True)
    hybrids, kernel = hybrid_similarity()
    np.save(WORK / "kernel.npy", kernel)
    parents, dna = parent_dna(hybrids)
    np.savez(WORK / "dna.npz", hybrids=hybrids, parents=parents, parent_dna=dna)
    print(len(hybrids), "hybrids,", len(parents), "parents,", dna.shape[1], "markers for the parents")
