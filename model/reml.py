"""Find how big each part of the genetics is (REML), then the values that go with it."""
import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular


def cov(size, parts, noise):
    v = np.diag(noise.astype(float))
    for s, k in zip(size, parts):
        if k is None:  # None = every hybrid only looks like itself
            v[np.diag_indices(len(v))] += s
        elif s:
            v += s * k
    return v


def loglik(size, parts, noise, y, x):
    try:
        low = cholesky(cov(size, parts, noise), lower=True, overwrite_a=True)
    except LinAlgError:
        return -np.inf
    a = solve_triangular(low, np.column_stack([x, y]), lower=True)
    a, c = a[:, :-1], a[:, -1]
    xx, xy = a.T @ a, a.T @ c
    return -0.5 * (2 * np.log(np.diag(low)).sum() + np.linalg.slogdet(xx)[1] + c @ c - xy @ np.linalg.solve(xx, xy))


def slope(size, parts, noise, y, x):
    """first derivative, curvature, fixed effects and P*y"""
    vi = np.linalg.inv(cov(size, parts, noise))
    vx = vi @ x
    xi = np.linalg.inv(x.T @ vx)
    beta = xi @ (vx.T @ y)
    py = vi @ y - vx @ beta
    u, trace = np.empty((len(y), len(parts))), np.empty(len(parts))
    for k, m in enumerate(parts):
        u[:, k] = py if m is None else m @ py
        mvx = vx if m is None else m @ vx
        trace[k] = (np.trace(vi) if m is None else np.vdot(vi, m)) - (xi * (vx.T @ mvx)).sum()
    xu = vx.T @ u
    curve = 0.5 * (u.T @ (vi @ u) - xu.T @ xi @ xu)
    return 0.5 * (py @ u - trace), (curve + curve.T) / 2, beta, py


def newton(size, score, curve, frozen):
    stay = (size <= 0) & (score <= 0)
    while True:
        free = ~(stay | frozen)
        move = np.zeros(len(size))
        if free.any():
            move[free] = np.linalg.lstsq(curve[np.ix_(free, free)], score[free], rcond=None)[0]
        bad = free & (size + move < 0) & (score <= 0)
        if not bad.any():
            break
        stay |= bad
    move[stay] = -size[stay]
    return move, free


def reml(y, noise, parts, x=None, steps=15):
    """gives (size of each part, fixed effects, P*y)"""
    x = np.ones((len(y), 1)) if x is None else x
    q = len(parts)
    var = y.var(ddof=1)
    size = np.full(q, max(var - noise.mean(), 0.01 * var) / max(q, 3))
    now = loglik(size, parts, noise, y, x)
    score, curve, beta, py = slope(size, parts, noise, y, x)
    for _ in range(steps):
        frozen = np.zeros(q, bool)
        for _ in range(q + 1):
            move, free = newton(size, score, curve, frozen)
            for cut in 0.5 ** np.arange(11):
                new = size + cut * move
                found = not (new[free] < 0).any()
                if found:
                    new = np.maximum(new, 0)
                    ll = loglik(new, parts, noise, y, x)
                    found = ll >= now - 1e-9
                if found:
                    break
            below = free & (size + cut * move < 0)
            if found or not below.any():
                break
            frozen |= below
        if not found:
            new = np.maximum(size + cut * move, 0)
            ll = loglik(new, parts, noise, y, x)
        change = abs(ll - now)
        size, now = new, ll
        score, curve, beta, py = slope(size, parts, noise, y, x)
        on = size > 0
        if change < 1e-6 and (np.abs(score[on]) < 1e-3).all() and (score[~on] <= 0).all():
            break
    else:
        print("  reml stopped before it was done, last values are used")
    return size, beta, py
