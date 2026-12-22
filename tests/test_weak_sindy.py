"""Weak SINDy: per-pixel temporal projection and a sparse result."""

import numpy as np
import pytest

from tr_sindy_app import sindy_core

pytest.importorskip("pysindy")


def _decay_dataset(n_frames=60, n_pix=400, dt=0.05, noise=0.02, seed=0):
    """Frame-major rows, same pixels each frame: u_t = -2 u, v_t = -v + 0.5 u."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames)[:, None] * dt
    u0 = rng.uniform(0.5, 1.5, n_pix)[None, :]
    v0 = rng.uniform(-1.0, 1.0, n_pix)[None, :]
    u = u0 * np.exp(-2 * t)
    v = (v0 + 0.5 * u0) * np.exp(-t) - 0.5 * u0 * np.exp(-2 * t)
    ut = -2 * u
    vt = -v + 0.5 * u
    X = 0.01 * rng.standard_normal((n_frames * n_pix, 8))
    X[:, 0] = u.ravel()
    X[:, 1] = v.ravel()
    Xdot = np.stack([ut.ravel(), vt.ravel()], axis=1)
    Xdot = Xdot + noise * rng.standard_normal(Xdot.shape)
    return X, Xdot, n_pix, dt


def test_weak_projection_needs_frame_layout():
    X, Xdot, n_pix, _ = _decay_dataset()
    _, _, applied = sindy_core._weak_project(X, Xdot, None, 1)
    assert not applied
    Xw, Xdw, applied = sindy_core._weak_project(X, Xdot, n_pix, 1)
    assert applied and Xw.shape == X.shape and Xdw.shape == Xdot.shape


def test_weak_sindy_is_sparse():
    X, Xdot, n_pix, dt = _decay_dataset()
    cfg = sindy_core.SINDyConfig(method="weak", degree=2, threshold=0.05)
    res = sindy_core.fit_sindy(X, Xdot, dt, cfg, rows_per_frame=n_pix)
    assert res["weak_projected"]
    coefs = np.asarray(res["model"].coefficients())
    n_terms = int(np.count_nonzero(np.abs(coefs) > 1e-12))
    # True model has 3 terms; the old unscaled threshold kept nearly all ~90.
    assert n_terms <= 8
    names = res["model"].get_feature_names()
    iu = names.index("x0")
    assert coefs[0, iu] == pytest.approx(-2.0, abs=0.3)
