"""The average of three smaller models.

parents  : DNA + how good the line and the tester are
climate  : DNA + how each hybrid reacts to the climate of the site
state    : one DNA model per old field, then average the fields of the same state
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components

from .data import per_field, to_predict
from .dna import gaussian
from .reml import reml


def add_at(idx, w, n):
    return np.bincount(idx, weights=w, minlength=n)


def past_rows(d, year):
    i = np.flatnonzero(d.has_yield & (d.year < year))
    n = np.bincount(d.env[i], minlength=len(d.envs))
    i = i[n[d.env[i]] > 1]
    return i, per_field(d.yld[i], d.env[i])


# ---- one number per hybrid from all old fields ----

def fit_one_year(cell, field, z, w):
    """z = hybrid value + field level, fields with more noise count less"""
    nc, nf = cell.max() + 1, field.max() + 1
    wc, wf = add_at(cell, w, nc), add_at(field, w, nf)
    avg = add_at(cell, w * z, nc) / wc
    m = np.zeros((nc, nf))
    m[cell, field] = w
    left = np.diag(wf) - m.T @ (m / wc[:, None])
    right = add_at(field, w * (z - avg[cell]), nf)
    level = np.zeros(nf)
    group = connected_components(m.T @ m > 0)[1]
    for g in range(group.max() + 1):
        k = np.flatnonzero(group == g)
        if len(k) > 1:
            level[k[1:]] = np.linalg.solve(left[np.ix_(k[1:], k[1:])], right[k[1:]])
        level[k] -= wf[k] @ level[k] / wf[k].sum()
    value = avg - m @ level / wc
    return level, z - level[field] - value[cell], w / wc[cell]


def field_noise(field, cell, cell_year, z, nf):
    """level and noise of every field, repeat until nothing moves"""
    years = [np.flatnonzero(cell_year[cell] == y) for y in np.unique(cell_year)]
    small = [(np.unique(cell[r], return_inverse=True)[1], *np.unique(field[r], return_inverse=True)) for r in years]
    n = np.bincount(field, minlength=nf)
    var, level = np.ones(nf), np.zeros(nf)
    held = np.zeros(nf, bool)
    for turn in range(200):
        w = 1 / var[field]
        new, rest, lev = np.zeros(nf), np.zeros(len(z)), np.zeros(len(z))
        for r, (c, ids, f) in zip(years, small):
            new[ids], rest[r], lev[r] = fit_one_year(c, f, z[r], w[r])
        rss, df = add_at(field, rest**2, nf), n - 1 - add_at(field, lev, nf)
        ok = df > 0
        pooled = rss[ok].sum() / df[ok].sum()
        raw = np.where(ok, rss / np.where(ok, df, 1), pooled)
        if turn:
            held |= df < 30
        few = held | (df < 30)  # too few hybrids, use the noise of all fields together
        est = np.where(few, pooled, np.maximum(raw, 0.05 * pooled))
        done = np.abs(new - level).max() <= 1e-4 and np.abs(est / var - 1).max() <= 1e-4
        used, var, level = var, est, new
        if done:
            break
    extra = np.where(few, raw / used, df / np.maximum(df - 4, 1))
    return level, used, extra


def year_noise(w, v, hyb, year, extra):
    """how much a hybrid changes from year to year"""
    nh, ny = hyb.max() + 1, year.max() + 1
    wh = add_at(hyb, w, nh)
    v = v - (add_at(hyb, w * v, nh) / wh)[hyb]
    lev = w / wh[hyb]
    if ny > 1:
        share = np.zeros((nh, ny))
        share[hyb, year] = w
        x = np.eye(ny)[year] - (share / wh[:, None])[hyb]
        inv = np.linalg.pinv(x.T @ (w[:, None] * x), hermitian=True)
        v = v - x @ (inv @ (x.T @ (w * v)))
        lev = lev + w * np.einsum("ij,jk,ik->i", x, inv, x)
    left = np.maximum(1 - lev, 0)
    return max(0.0, ((w * v * v).sum() - (left * extra).sum()) / (w * left).sum())


def hybrid_values(d, i, z):
    """gives hybrid ids, their value, their noise and the share of each year"""
    ids, h = np.unique(d.hyb[i], return_inverse=True)
    years, y = np.unique(d.year[i], return_inverse=True)
    fields, f = np.unique(d.env[i], return_inverse=True)
    code, cell = np.unique(h * len(years) + y, return_inverse=True)
    ch, cy = code // len(years), code % len(years)
    level, var, extra = field_noise(f, cell, cy, z, len(fields))
    w = 1 / var[f]
    cw = np.bincount(cell, w)
    cv = np.bincount(cell, w * (z - level[f])) / cw
    s2 = year_noise(cw, cv, ch, cy, np.bincount(cell, w * extra[f]) / cw)
    trust = 1 / (s2 + 1 / cw)
    total = np.bincount(ch, trust)
    share = np.zeros((len(ids), len(years)))
    share[ch, cy] = trust / total[ch]
    return ids, np.bincount(ch, trust * cv) / total, 1 / total, share


# ---- DNA models on that number ----

def block(kernel, row, own):
    """kernel between the training hybrids. row -1 = no DNA"""
    k = np.zeros((len(row), len(row)))
    g = np.flatnonzero(row >= 0)
    k[np.ix_(g, g)] = kernel[np.ix_(row[g], row[g])]
    none = np.flatnonzero(row < 0)
    k[none, none] = own
    return k


def spread(kernel, row, py):
    g = row >= 0
    return kernel[:, row[g]] @ py[g]


def dna_model(d, vals, sides=None, steps=15):
    """value of every hybrid = parents + the hybrid itself + DNA (+ line and tester DNA)"""
    ids, y, noise, share = vals
    table = d.parent_table.astype(float)
    row = np.where(ids < d.n_dna, ids, -1)
    parts = [table[ids] @ table[ids].T, None, block(d.raw_kernel, row, 1.0)]
    side_rows = []
    if sides is not None:
        for k in (0, 1):
            r = np.where(row >= 0, d.parent[ids, k], -1)
            side_rows.append(r)
            parts.append(block(sides, r, 0.0))
    size, beta, py = reml(y, noise, parts, share, steps)
    out = beta[-1] + size[0] * (table @ (table[ids].T @ py))
    out[ids] += size[1] * py
    out[: d.n_dna] += size[2] * spread(d.raw_kernel, row, py)
    none = row < 0
    out[ids[none]] += size[2] * py[none]
    for k, r in enumerate(side_rows):
        effect = size[3 + k] * spread(sides, r, py)
        p = d.parent[: d.n_dna, k]
        out[: d.n_dna] += np.where(p >= 0, effect[p], 0)
    return out


def parent_similarity(d):
    known = ~np.isnan(d.parent_dna).any(1)
    x = d.parent_dna[known]
    x = x - x.mean(0)
    k = gaussian(x @ x.T)
    k = k @ k
    out = np.zeros((len(known), len(known)))
    out[np.ix_(known, known)] = (k + k.T) / (2 * np.diag(k).mean())
    return out


def climate_part(d, i, z, year, base):
    """hybrids with 8 or more fields get a slope on the climate, DNA gives it to the others"""
    fine = ~np.isnan(d.weather).any(1)
    i, z = i[fine[d.env[i]]], z[fine[d.env[i]]]
    fields = np.unique(d.env[i])
    sites = np.unique(d.site[fields])
    of_site = {s: k for k, s in enumerate(sites)}
    clim = np.array([d.weather[fields[d.site[fields] == s]].mean(0) for s in sites])
    x = clim[[of_site[s] for s in d.site[fields]]]
    mid, sd = x.mean(0), x.std(0)
    flat = sd <= 1e-12 * np.maximum(np.abs(mid), 1)
    norm = lambda a: np.where(flat, 0, (a - mid) / np.where(flat, 1, sd))
    axis = np.linalg.svd(norm(x), full_matrices=False)[2][:3].T
    unit = (norm(x) @ axis).std(0)
    pc = norm(clim) @ axis / unit
    score = pc[[of_site.get(s, 0) for s in d.site[d.env[i]]]]

    seen = np.zeros((d.n, 3))
    n = np.bincount(d.hyb[i], minlength=d.n)
    for k in range(3):
        seen[:, k] = add_at(d.hyb[i], score[:, k], d.n) / np.maximum(n, 1)
    ids, slopes, inv, rss, df = [], [], [], 0.0, 0
    order = np.argsort(d.hyb[i], kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(d.hyb[i][order])) + 1):
        h = d.hyb[i[rows[0]]]
        a = np.column_stack([np.ones(len(rows)), score[rows]])
        if len(rows) < 8 or h >= d.n_dna or np.linalg.matrix_rank(a) < 4:
            continue
        v = np.linalg.inv(a.T @ a)
        b = v @ (a.T @ z[rows])
        rss += ((z[rows] - a @ b) ** 2).sum()
        df += len(rows) - 4
        ids.append(h)
        slopes.append(b[1:])
        inv.append(np.diag(v)[1:])
    ids, slopes, noise = np.array(ids), np.array(slopes), rss / df * np.array(inv)
    g = block(d.raw_kernel, ids, 1.0)
    full = np.zeros((d.n, 3))
    for k in range(3):
        size, beta, py = reml(slopes[:, k], noise[:, k], [g, None], steps=60)
        full[: d.n_dna, k] = beta[0] + size[0] * spread(d.raw_kernel, ids, py)
        full[ids, k] += size[1] * py

    r = to_predict(d, year)
    known = np.array([s in of_site for s in d.site[d.env[r]]])
    here = pc[[of_site.get(s, 0) for s in d.site[d.env[r]]]]
    h = d.hyb[r]
    return base[h] + np.where(known, (full[h] * (here - seen[h])).sum(1), 0)


def one_field(kern, z, w, lam=None):
    """DNA model of one field. lam = DNA size / noise size"""
    root = np.sqrt(w)
    e, u = np.linalg.eigh(root[:, None] * kern * root)
    e = np.where(e < 1e-10 * e.max(), 0, e)
    a, b = u.T @ root, u.T @ (root * z)

    def loss(t):
        s = 10**t * e + 1
        aa, ab, bb = (a * a / s).sum(), (a * b / s).sum(), (b * b / s).sum()
        return (len(z) - 1) * np.log(bb - ab * ab / aa) + np.log(s).sum() + np.log(aa)

    t = np.log10(lam) if lam else None
    if t is None:
        grid = np.linspace(-3, 3, 121)
        val = [loss(g) for g in grid]
        k = int(np.argmin(val))
        res = minimize_scalar(loss, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 120)]), method="bounded", options={"xatol": 1e-9})
        t = res.x if res.fun < val[k] else grid[k]
    s = 10**t * e + 1
    mu = (a * b / s).sum() / (a * a / s).sum()
    return t, 10**t * root * (u @ ((b - mu * a) / s))


def state_model(d, i, z, year):
    rows = {}
    for e in np.unique(d.env[i]):
        m = (d.env[i] == e) & (d.hyb[i] < d.n_dna)
        if m.sum() >= 100:
            rows[e] = (d.hyb[i[m]], z[m], d.plots[i[m], 0])
    fit = {e: one_field(d.raw_kernel[np.ix_(h, h)], v, w) for e, (h, v, w) in rows.items()}
    inside = [10**t for t, _ in fit.values() if abs(t) < 2.95 - 1e-9]
    pred = {}
    for e, (h, v, w) in rows.items():
        t, alpha = fit[e]
        if abs(t) >= 2.95 - 1e-9 and inside:  # search hit the edge, take the usual size
            alpha = one_field(d.raw_kernel[np.ix_(h, h)], v, w, np.median(inside))[1]
        pred[e] = d.raw_kernel[:, h] @ alpha
    r = to_predict(d, year)
    out = np.zeros(len(r))
    for e in np.unique(d.env[r]):
        own = [p for f, p in pred.items() if d.state[f] == d.state[e]]
        m = d.env[r] == e
        out[m] = np.mean(own if len(own) >= 3 else list(pred.values()), 0)[d.hyb[r[m]]]
    return out


def small_models(d, year):
    """gives the average and the three models, for to_predict(d, year)"""
    i, z = past_rows(d, year)
    r = to_predict(d, year)
    vals = hybrid_values(d, i, z)
    simple = dna_model(d, vals)
    members = {
        "parents": dna_model(d, vals, parent_similarity(d), steps=60)[d.hyb[r]],
        "climate": climate_part(d, i, z, year, simple),
        "state": state_model(d, i, z, year),
    }
    members = {k: per_field(v, d.env[r]) for k, v in members.items()}
    members["simple"] = per_field(simple[d.hyb[r]], d.env[r])
    mix = members["parents"] + members["climate"] + members["state"]
    return per_field(mix, d.env[r]), members
