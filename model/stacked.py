"""Main part = first stage (11 DNA forecasts) + joint model of hybrids and fields + a small ridge on top."""
import numpy as np
import scipy.linalg as sl

from .data import corr, per_field, to_predict
from .lines import group_table, hybrid_value

FIRST_YEAR = 2014
KNOWN_SHARE = 1 / 3  # lines we hide when we practice on an old year

# weight of (DNA, DNA squared, parents), own part, total size
YIELD_MODELS = [(1, 0, 0, 0.05, 0.4), (0.6, 0, 0.4, 0.05, 0.6), (0, 1, 0, 0.05, 0.3)]
TRAIT_MODEL = (0.7, 0, 0.3, 0.05, 0.8)
TRAIT_COLS = [1, 3, 4, 5, 6, 7, 8, 9]  # silk, plant, ear, moisture, test weight, stand, root lodging, stalk lodging
STAND = 7

# joint model: how much two fields share, for each reason
FIELD_LINK = {"all": 0.30, "climate": 0.08, "latitude": 0.08, "state": 0.04, "site": 0.04, "same": 0.10}
RIDGE_MAIN, RIDGE_EXTRA = 1500, 6000


class Kernels:
    def __init__(self, d):
        n, g = d.n, d.n_dna
        k = d.raw_kernel.astype(np.float32)
        m = k.mean(0)
        k = k - m[:, None] - m[None] + k.mean()
        k /= np.diag(k).mean()
        k2 = k @ k
        k2 /= np.diag(k2).mean()
        self.dna, self.dna2 = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
        self.dna[:g, :g], self.dna2[:g, :g] = k, k2
        self.parents = d.parent_table @ d.parent_table.T / 2

    def mix(self, a, b, c, own, size):
        out = np.zeros_like(self.dna)
        for w, k in ((a, self.dna), (b, self.dna2), (c, self.parents)):
            if w:
                out += np.float32(w * size) * k
        out[np.diag_indices(len(out))] += own
        return out


def vigour(d):
    """how different the two parents are. more different -> usually more yield"""
    a, b = d.parent[:, 0], d.parent[:, 1]
    x = d.parent_dna
    have = ~np.isnan(x).all(1)
    ok = a >= 0
    ok[ok] = have[a[ok]] & have[b[ok]]
    h = np.full(d.n, np.nan)
    h[ok] = np.abs(x[a[ok]] - x[b[ok]]).mean(1) / np.nanmax(x)
    mid = np.nanmean(h)
    return np.clip((np.where(np.isnan(h), mid, h) - mid) / 0.0165, -6, 4)


def field_z(d, values, use):
    i = np.flatnonzero(use & ~np.isnan(values))
    v, e, n = values[i], d.env[i], len(d.envs)
    c = np.bincount(e, minlength=n)
    m = np.bincount(e, v, n) / np.maximum(c, 1)
    sd = np.sqrt(np.bincount(e, (v - m[e]) ** 2, n) / np.maximum(c - 1, 1))
    ok = ((c >= 20) & (sd > 1e-9))[e]
    return i[ok], np.clip((v[ok] - m[e[ok]]) / sd[e[ok]], -4, 4)


def hidden(d, year, q):
    """to practice on old year q, hide some of its lines and hybrids everywhere, so it has new hybrids too"""
    out = np.zeros(d.n, bool)
    if q == year:
        return out
    rng = np.random.default_rng(7000 + q * 10)
    h = np.unique(d.hyb[d.has_yield & (d.year == q)])
    h = h[h < d.n_dna]
    lines = np.unique(d.parent[h, 0])
    lines = lines[lines >= 0]
    lost = rng.choice(lines, int(len(lines) * KNOWN_SHARE), replace=False)
    out = np.isin(d.parent, lost).any(1)
    rest = h[~out[h]]
    out[rng.choice(rest, len(rest) // 4, replace=False)] = True
    return out


def training(d, year, q):
    return (d.year < year) & (d.year != q) & ~hidden(d, year, q)[d.hyb]


# ---- first stage ----

def blup(d, cov, i, z, plots, s_year=0.05, s_field=0.35, s_plot=0.45):
    """best guess for every hybrid, field means are taken out"""
    w = 1 / (s_field + s_plot / np.maximum(plots, 1))
    pair, p = np.unique(d.hyb[i] * 10000 + d.year[i], return_inverse=True)
    h, back = np.unique(pair // 10000, return_inverse=True)
    e = np.unique(d.env[i], return_inverse=True)[1]
    n, ne = len(pair), e.max() + 1
    we = np.bincount(e, w)
    b = np.bincount(e * n + p, w, ne * n).reshape(ne, n).astype(np.float32)
    c = -(b / we[:, None].astype(np.float32)).T @ b
    dia = np.diag_indices(n)
    c[dia] += np.bincount(p, w, n)
    right = np.bincount(p, w * (z - (np.bincount(e, w * z) / we)[e]), n)

    rows = cov[h]
    v = rows[:, h][:, back][back]
    v[dia] += s_year
    a = np.asfortranarray(c @ v)
    a[dia] += 1
    lu = sl.lu_factor(a, check_finite=False)
    x = sl.lu_solve(lu, right.astype(np.float32), check_finite=False).astype(float)
    x += sl.lu_solve(lu, (right - a @ x.astype(np.float32)).astype(np.float32), check_finite=False)
    return rows.T @ np.bincount(back, x, len(h)).astype(np.float32)


def first_stage(d, kern, year, q):
    tr = training(d, year, q)
    out = np.empty((d.n, 11), np.float32)
    i, z = field_z(d, d.yld, tr)
    for k, m in enumerate(YIELD_MODELS):
        out[:, k] = blup(d, kern.mix(*m), i, z, d.plots[i, 0])
    cov = kern.mix(*TRAIT_MODEL)
    for k, t in enumerate(TRAIT_COLS):
        i, z = field_z(d, d.mean[:, t], tr)
        out[:, 3 + k] = blup(d, cov, i, z, d.plots[i, t], s_field=0.2, s_plot=0.4)
    return out, kind_of(d, tr & d.has_yield)


def kind_of(d, tr):
    """0 = hybrid seen before, 1 = both parents seen, 2 = one or no parent seen"""
    seen = np.zeros(d.n, bool)
    seen[d.hyb[tr]] = True
    par = np.zeros(d.parent_table.shape[1], bool)
    p = d.parent[seen]
    par[p[p >= 0]] = True
    both = (d.parent[:, 0] >= 0) & par[d.parent].all(1)
    return np.where(seen, 0, np.where(both, 1, 2))


# ---- joint model ----

def main_weather(d):
    """temperature, humidity, rain and soil water, per month"""
    return d.weather[:, np.r_[0:6, 12:18, 24:30, 60:66, 72:78]]


def climate_likeness(d, year):
    past = d.env_year <= year
    sites = np.unique(d.site[past])
    x = np.full((len(sites), 30), np.nan)
    wx = main_weather(d)
    for k, s in enumerate(sites):
        w = wx[past & (d.site == s)]
        w = w[~np.isnan(w).any(1)]
        if len(w):
            x[k] = w.mean(0)
    bad = np.isnan(x).any(1)
    z = (x - x[~bad].mean(0)) / (x[~bad].std(0) + 1e-9)
    z[bad] = 0
    pc = z @ np.linalg.svd(z[~bad], full_matrices=False)[2][:4].T
    pc /= pc[~bad].std(0)
    like = np.exp(-((pc[:, None] - pc[None]) ** 2).sum(2) / 2)
    state = np.array([s[:2] for s in sites])
    same = state[:, None] == state[None]
    like = np.where(bad[:, None] | bad[None], np.where(same, 1, 0.3), np.maximum(like, 0.5 * same))
    np.fill_diagonal(like, 1)

    where = {s: k for k, s in enumerate(sites)}
    j = np.array([where.get(s, -1) for s in d.site])
    full = like[np.ix_(j, j)]
    full[j < 0] = 0
    full[:, j < 0] = 0
    val, vec = np.linalg.eigh((full + full.T) / 2)
    return (vec * np.maximum(val, 0)) @ vec.T


def field_links(d, year):
    same = lambda a: (a[:, None] == a[None]).astype(float)
    part = {
        "all": np.ones((len(d.envs),) * 2),
        "climate": climate_likeness(d, year),
        "latitude": np.exp(-((d.lat[:, None] - d.lat[None]) ** 2) / 18),
        "state": same(d.state),
        "site": same(d.site),
        "same": np.eye(len(d.envs)),
    }
    dna = sum(w * part[k] for k, w in FIELD_LINK.items())
    parents = (dna - 0.10 * part["same"]) / 4 + 0.04 * part["same"]
    groups = 0.03 * part["climate"] + 0.03 * part["latitude"] + 0.04 * part["same"]
    return dna, parents, 0.02 * part["all"], 0.02 * part["all"] + 0.02 * same(d.env_year), groups, 0.02 * part["all"]


def field_trust(d, i, z):
    """a field that agrees with the other fields gets more weight"""
    s, n = np.bincount(d.hyb[i], z, d.n), np.bincount(d.hyb[i], minlength=d.n)
    out = np.ones(len(d.envs))
    for e in np.unique(d.env[i]):
        m = d.env[i] == e
        h, v = d.hyb[i[m]], z[m]
        k = n[h] >= 3
        if k.sum() >= 25:
            out[e] = np.clip(0.3 + 2.5 * max(corr((s[h[k]] - v[k]) / (n[h[k]] - 1), v[k]), 0), 0.3, 2)
    return out


def fix_stand(d, i, z):
    """take out half of the yield that only comes from how many plants stand in the plot"""
    z = z.copy()
    stand = d.mean[i, STAND]
    old = z.copy()
    for e in np.unique(d.env[i]):
        k = np.flatnonzero((d.env[i] == e) & ~np.isnan(stand))
        if len(k) < 40 or stand[k].std() < 1e-9:
            continue
        x = np.clip((stand[k] - stand[k].mean()) / stand[k].std(), -4, 2)
        z[k] -= 0.5 * (x * old[k]).mean() / (x * x).mean() * x
    return z


def solve_joint(hyb, env, z, noise, parts, tol=1e-4):
    """parts = (hybrid kernel, field kernel). the hybrid kernel is a matrix, ("wide", table) = table@table.T, or None.

    all hybrid x field numbers together are too big for one matrix, so we use conjugate gradients.
    a simpler version of the model (one common hybrid value + field means) is solved exact as starting help.
    """
    n, ne = hyb.max() + 1, env.max() + 1
    f = np.float32

    def times(k, t):
        if k is None:
            return t
        return k[1] @ (k[1].T @ t) if isinstance(k, tuple) else k @ t

    rest = noise.astype(float)
    common = 1e-4 * np.eye(n)
    for k, e in parts:
        avg = (e.sum() - np.trace(e)) / (ne * (ne - 1))
        dia = np.ones(n) if k is None else (k[1] ** 2).sum(1) if isinstance(k, tuple) else np.diag(k)
        rest += dia[hyb] * (np.diag(e)[env] - avg)
        common += avg * (np.eye(n) if k is None else k[1] @ k[1].T if isinstance(k, tuple) else k)
    inv = 1 / rest
    gram = np.zeros((n + ne, n + ne))
    gram[hyb, n + env] = inv
    gram += gram.T
    gram[np.diag_indices(n + ne)] = np.r_[np.bincount(hyb, inv, n), np.bincount(env, inv, ne)]
    root = np.eye(n + ne)
    for add in (1e-4, 1e-3, 1e-2, 0.1):
        try:
            root[:n, :n] = sl.cholesky(common + add * np.eye(n), lower=True)
            break
        except sl.LinAlgError:
            pass
    mid = root.T @ gram @ root
    mid[np.diag_indices(n + ne)] += 1
    half = sl.solve_triangular(sl.cholesky(mid, lower=True), root.T, lower=True)
    help_ = half.T @ half
    del gram, common, root, mid, half

    def guess(r):
        y = inv * r
        t = help_ @ np.r_[np.bincount(hyb, y, n), np.bincount(env, y, ne)]
        return y - inv * (t[hyb] + t[n + env])

    grid = np.zeros((n, ne), f)
    parts = [(k, e.astype(f)) for k, e in parts]
    noise = noise.astype(f)

    def mult(a):
        a = a.astype(f)
        grid[hyb, env] = a
        out = sum(times(k, grid @ e) for k, e in parts)
        return (out[hyb, env] + noise * a + np.bincount(env, a, ne).astype(f)[env]).astype(float)

    x, r = np.zeros(len(z)), z.astype(float)
    y = guess(r)
    p, ry, stop = y.copy(), r @ y, tol * np.linalg.norm(z)
    for _ in range(400):
        q = mult(p)
        a = ry / (p @ q)
        x += a * p
        r -= a * q
        if np.linalg.norm(r) < stop:
            break
        y = guess(r)
        new = r @ y
        p = y + new / ry * p
        ry = new
    grid[:] = 0
    grid[hyb, env] = x
    return grid


def joint_model(d, kern, year, q, extra=()):
    """forecast of year q, for each hybrid in each field. extra = tables from extra_tables"""
    i, z = field_z(d, d.yld, training(d, year, q))
    noise = (1.0 + 1.3 / np.maximum(d.plots[i, 0], 1)) / field_trust(d, i, z)[d.env[i]]
    z = fix_stand(d, i, z)
    links = field_links(d, year)[: 4 + len(extra)]
    h, hi = np.unique(d.hyb[i], return_inverse=True)
    e, ei = np.unique(d.env[i], return_inverse=True)
    par = d.parent_table / np.float32(np.sqrt(2))
    vig = vigour(d)[:, None].astype(np.float32)
    inside = [kern.dna[np.ix_(h, h)], ("wide", par[h]), ("wide", vig[h]), None]
    inside += [("wide", x[h]) for x in extra]
    grid = solve_joint(hi, ei, z, noise, [(k, l[np.ix_(e, e)]) for k, l in zip(inside, links)])

    r = to_predict(d, q)
    hr, a = np.unique(d.hyb[r], return_inverse=True)
    er, b = np.unique(d.env[r], return_inverse=True)
    t = [grid @ l[np.ix_(e, er)].astype(np.float32) for l in links]
    out = kern.dna[np.ix_(hr, h)] @ t[0] + par[hr] @ (par[h].T @ t[1]) + vig[hr] @ (vig[h].T @ t[2])
    for x, s in zip(extra, t[4:]):
        out += x[hr] @ (x[h].T @ s)
    place = np.full(d.n, -1)
    place[h] = np.arange(len(h))
    old = place[hr] >= 0
    out[old] += t[3][place[hr[old]]]
    return out[a, b]


def extra_tables(d, line_value):
    """DNA groups of the parents, and their value in other public trials"""
    return group_table(d), hybrid_value(d, line_value)


# ---- ridge on top ----

def trait_slopes(d):
    """in each field: how strong each trait goes together with yield"""
    out = np.full((len(d.envs), len(TRAIT_COLS)), np.nan)
    for e in range(len(d.envs)):
        i = np.flatnonzero((d.env == e) & d.has_yield)
        for k, t in enumerate(TRAIT_COLS):
            m = i[~np.isnan(d.mean[i, t])]
            if len(m) >= 40 and d.mean[m, t].std() > 1e-9:
                out[e, k] = corr(d.mean[m, t], d.yld[m])
    return out


def site_slopes(d, slopes, year, q):
    """slopes of the same site in other years, pulled to the average when there are few years"""
    past = (d.env_year < year) & (d.env_year != q)
    avg = np.nanmean(slopes[past], 0)
    out = np.zeros((len(d.envs), len(TRAIT_COLS)))
    for e in np.flatnonzero(d.env_year == q):
        s = slopes[past & (d.site == d.site[e])]
        out[e] = (np.nansum(s, 0) + 2 * avg) / ((~np.isnan(s)).sum(0) + 2) - avg
    return out


def weather_scores(d, year):
    x = main_weather(d)
    past = (d.env_year < year) & ~np.isnan(x).any(1)
    z = np.nan_to_num((x - x[past].mean(0)) / (x[past].std(0) + 1e-9))
    pc = z @ np.linalg.svd(z[past], full_matrices=False)[2][:4].T
    return pc / pc[past].std(0)


def inputs(d, year, q, stage, joint, slopes, vig, wx):
    """one row per hybrid and field of year q"""
    r = to_predict(d, q)
    e, h = d.env[r], d.hyb[r]
    f = per_field(stage[h], e)
    v = vig[h]
    v = v - (np.bincount(e, v) / np.maximum(np.bincount(e), 1))[e]
    j = per_field(joint, e)
    site = site_slopes(d, slopes, year, q)[e]
    x = [f, v[:, None], j[:, None], f[:, 3:] * site * 5]
    x += [f[:, [1, 3, 4, 6, 10]] * wx[e][:, [k]] for k in range(wx.shape[1])]
    return np.hstack(x), j


def saved(cache, name, make):
    """the fits are slow, so keep them on disk"""
    if cache is None:
        return make()
    path = cache / f"{name}.npz"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        out = make()
        np.savez(path, *(out if isinstance(out, tuple) else (out,)))
        print("  done", name, flush=True)
    with np.load(path) as f:
        out = tuple(f[k] for k in f.files)
    return out if len(out) > 1 else out[0]


def stacked(d, year, cache=None, line_value=None):
    """forecast for to_predict(d, year). also gives the joint model alone and the kind of each hybrid

    line_value: one number per parent line, adds the two extra tables to the joint model
    """
    extra = () if line_value is None else extra_tables(d, line_value)
    joint_name = "joint_lines" if extra else "joint"
    kern = Kernels(d)
    slopes, vig, wx = trait_slopes(d), vigour(d), weather_scores(d, year)
    rows, target, kinds = [], [], []
    for q in range(FIRST_YEAR, year + 1):
        keep = cache if q != 2025 else None  # 2025 is our held back year, don't leave a forecast of it on disk
        stage, kind = saved(keep, f"{year}_{q}_stage", lambda: first_stage(d, kern, year, q))
        joint = saved(keep, f"{year}_{q}_{joint_name}", lambda: joint_model(d, kern, year, q, extra))
        x, j = inputs(d, year, q, stage, joint, slopes, vig, wx)
        r = to_predict(d, q)
        if q < year:
            rows.append(x)
            target.append(per_field(d.yld[r], d.env[r]))
            kinds.append(kind[d.hyb[r]])
    a, t, k = np.concatenate(rows), np.concatenate(target), np.concatenate(kinds)
    n = np.bincount(k, minlength=3) + 1
    w = 1 / np.sqrt(n)[k] * np.sqrt(n.mean())
    punish = np.full(a.shape[1], float(RIDGE_EXTRA))
    punish[:13] = RIDGE_MAIN
    punish[0] = RIDGE_MAIN / 10
    beta = np.linalg.solve((a * w[:, None]).T @ a + np.diag(punish), a.T @ (w * t))
    ridge = per_field(x @ beta, d.env[r])
    return per_field(ridge + j, d.env[r]), j, kind[d.hyb[r]]
