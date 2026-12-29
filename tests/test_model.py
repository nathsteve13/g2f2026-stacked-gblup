"""Fast tests on a small made up dataset, no competition data needed."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from model.data import finish, per_field, to_predict
from model.dna import clean_name, gaussian, merge_same, read_calls
from model.lines import GUESSES, SOURCES, VALUES, hybrid_value, line_groups
from model.reml import reml
from model.score import score
from model.small_models import small_models
from model.stacked import solve_joint, stacked


@pytest.fixture(scope="module")
def small():
    rng = np.random.default_rng(1)
    lines, testers = 60, 4
    dna = rng.integers(0, 2, (lines + testers, 300)).astype(float)
    pairs = np.array([[a, lines + b] for a in range(lines) for b in range(testers)])
    x = dna[pairs].mean(1)
    x -= x.mean(0)
    effect = rng.normal(size=300)
    good = x @ effect
    good /= good.std()
    envs = [f"{s}_{y}" for y in range(2014, 2019) for s in ("IAH1", "IAH2", "NEH1", "TXH1", "WIH1")]
    year, env, hyb, y = [], [], [], []
    for e, name in enumerate(envs):
        for h in rng.choice(len(pairs), 130, replace=False):
            year.append(int(name[-4:]))
            env.append(e)
            hyb.append(h)
            y.append(10 + good[h] + rng.normal())
    mean = np.column_stack([y] + [np.array(y) * rng.normal() + rng.normal(size=len(y)) for _ in range(9)])
    d = SimpleNamespace(
        year=np.array(year), env=np.array(env), hyb=np.array(hyb), mean=mean, plots=np.ones_like(mean),
        envs=np.array(envs), hybrids=np.array([f"L{a}/T{b}" for a, b in pairs]), parent=pairs, parent_dna=dna,
        true_line=dna @ effect,
        weather=rng.normal(size=(len(envs), 78)), lat=rng.uniform(30, 45, len(envs)), raw_kernel=gaussian(x @ x.T),
    )
    return finish(d)


def test_names():
    assert clean_name(" b/a ") == clean_name("A/B") == "A/B"
    assert clean_name("b73") == "B73"


def test_read_calls():
    assert read_calls(b"0/0\t0|1\t1/1\t./.", 4).tolist() == [0, 1, 2, -1]
    assert read_calls(b"0/0:9\t.\t1/1:3", 3).tolist() == [0, -1, 2]


def test_merge_same():
    first, both = merge_same(np.array([[-1, 2, 1]], np.int8), ["A/B", "C/D", "A/B"], ["A/B", "C/D"])
    assert first.tolist() == [[-1, 2]] and both.tolist() == [[1, 2]]


def test_reml_finds_the_size():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 900))
    k = x @ x.T / 900
    y = 3 + np.linalg.cholesky(k + 1e-8 * np.eye(600)) @ rng.normal(size=600) * np.sqrt(2) + rng.normal(size=600)
    size, beta, _ = reml(y, np.ones(600), [k])
    assert size[0] == pytest.approx(2, rel=0.3)
    assert beta[0] == pytest.approx(3, abs=0.3)


def test_joint_solver_is_exact():
    rng = np.random.default_rng(0)
    a, t = rng.normal(size=(30, 40)), rng.normal(size=(30, 3))
    k, e1, e2 = a @ a.T / 40, 0.3 + 0.1 * np.eye(6), 0.1 + 0.05 * np.eye(6)
    hyb, env = np.divmod(np.sort(rng.choice(180, 120, replace=False)), 6)
    z, noise = rng.normal(size=120), rng.uniform(0.5, 2, 120)
    grid = solve_joint(hyb, env, z, noise, [(k, e1), (("wide", t), e2), (None, e2)], tol=1e-7)
    big = k[hyb][:, hyb] * e1[env][:, env] + (t @ t.T)[hyb][:, hyb] * e2[env][:, env]
    big += (hyb[:, None] == hyb) * e2[env][:, env] + np.diag(noise) + (env[:, None] == env)
    assert np.allclose(grid[hyb, env], np.linalg.solve(big, z), atol=1e-4)


def test_model_works_and_never_uses_the_test_year(small):
    new = stacked(small, 2018)[0]
    mix = small_models(small, 2018)[0]
    r = to_predict(small, 2018)
    p = per_field(new + mix, small.env[r])
    assert score(small, r, p) > 0.4

    other = SimpleNamespace(**vars(small))
    other.mean = small.mean.copy()
    last = small.year == 2018
    other.mean[last] = np.random.default_rng(5).normal(size=other.mean[last].shape)
    finish(other)
    assert np.allclose(new, stacked(other, 2018)[0])
    assert np.allclose(mix, small_models(other, 2018)[0])


def test_line_files():
    rows = list(csv.DictReader(open(VALUES, newline="")))
    names = [r["line"] for r in rows]
    assert names == sorted(set(names))
    assert all(any(r[s] for s in SOURCES) for r in rows)
    assert np.isfinite(np.loadtxt(GUESSES)).all()


def test_line_groups_and_values(small):
    g = line_groups(small, 5)
    assert len(g) == len(small.parent_dna) and 0 <= g.min() and g.max() < 5
    v = hybrid_value(small, np.random.default_rng(2).normal(size=len(small.parent_dna)))
    assert abs(v.mean()) < 1e-4 and abs(v.std() - 1) < 1e-4


def test_line_values_help_and_never_use_the_test_year(small):
    good = small.true_line
    r = to_predict(small, 2018)
    without, joint = stacked(small, 2018)[:2]
    new, joint_lines = stacked(small, 2018, line_value=good)[:2]
    assert not np.allclose(joint, joint_lines)
    assert score(small, r, new) > score(small, r, without) - 0.02

    other = SimpleNamespace(**vars(small))
    other.mean = small.mean.copy()
    last = small.year == 2018
    other.mean[last] = np.random.default_rng(6).normal(size=other.mean[last].shape)
    finish(other)
    assert np.allclose(new, stacked(other, 2018, line_value=good)[0])
