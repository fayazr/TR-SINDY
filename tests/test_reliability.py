"""Uncertainty quantification and out-of-distribution checks."""

from __future__ import annotations

import numpy as np
import pytest

from tr_sindy_app import reliability, sindy_core
from tr_sindy_app.bridge.handlers import SindySession

pytest.importorskip("pysindy")


def _decaying_vortex(n: int = 24, h: int = 32, w: int = 32, noise: float = 0.002, seed: int = 0, boost_after=None):
    """Taylor–Green-like field decaying in time, with optical-flow-like noise."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / float(w) * 2 * np.pi
    u = np.empty((n, h, w), np.float32)
    v = np.empty((n, h, w), np.float32)
    for f in range(n):
        a = 0.05 * np.exp(-0.05 * f)
        if boost_after is not None and f >= boost_after:
            a *= 6.0  # a regime the training frames never saw
        u[f] = a * np.sin(x) * np.cos(y) + noise * rng.standard_normal((h, w))
        v[f] = -a * np.cos(x) * np.sin(y) + noise * rng.standard_normal((h, w))
    return u, v


def _run(u, v, **kw):
    cfg = sindy_core.SINDyConfig(degree=2, threshold=0.05)
    return reliability.sindy_reliability(
        u, v, 1.0 / 24.0, 1e-3, cfg, SindySession._frame_features, n_models=5, pixels_per_frame=600, **kw
    )


def test_band_is_calibrated_on_held_out_frames():
    u, v = _decaying_vortex()
    rel = _run(u, v)
    cov = rel["coverage"]
    assert cov["calibration"] >= 0.9
    # Coverage on frames the calibration never saw should stay near 95 %.
    assert cov["test"] is not None and cov["test"] >= 0.8
    assert len(rel["per_frame"]["band"]) == u.shape[0]
    assert rel["maps"]["band"].shape == u.shape[1:]
    assert rel["coefficients"], "ensemble should keep some terms"
    for row in rel["coefficients"]:
        assert 0.0 < row["inclusion"] <= 1.0
        assert row["ci_low"] <= row["mean"] <= row["ci_high"] or row["inclusion"] < 1.0


def test_in_distribution_frames_are_not_flagged():
    u, v = _decaying_vortex()
    rel = _run(u, v)
    rates = np.asarray(rel["per_frame"]["ood_rate"])
    fit = rel["fit_frames"]
    # ~1 % of training pixels exceed the 99th-percentile threshold by design.
    assert abs(rates[fit].mean() - 0.01) < 0.01
    assert rel["ood"]["flagged_frames"] == []


def test_shifted_regime_is_flagged_out_of_distribution():
    u, v = _decaying_vortex(boost_after=17)
    rel = _run(u, v, train_fraction=0.7)
    flagged = set(rel["ood"]["flagged_frames"])  # 1-based
    assert {f + 1 for f in range(18, 24)} <= flagged
    assert not flagged & {f + 1 for f in rel["fit_frames"]}


def test_input_shift_detects_calibration_and_range_changes():
    rng = np.random.default_rng(1)
    u = 0.02 * rng.standard_normal((8, 16, 16))
    v = 0.02 * rng.standard_normal((8, 16, 16))
    stats = reliability.flow_input_stats(u, v, mpp=1e-3, fps=30.0)
    same = reliability.input_shift(stats, u[0], v[0], 1e-3, 30.0)
    assert not same["is_ood"]
    faster = reliability.input_shift(stats, 5 * u[0], 5 * v[0], 1e-3, 30.0)
    assert faster["is_ood"] and faster["outside_rate"] > 0.05
    recal = reliability.input_shift(stats, u[0], v[0], 2e-3, 30.0)
    assert recal["is_ood"] and "calibration" in recal["verdict"]
