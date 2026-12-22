"""Regression tests for the Drishti Vision ML fixes (Dec 2026).

* PINN: non-dimensional Navier-Stokes training must recover an analytic
  flow (the old model returned a featureless field).
* Checkpoints: reloaded models must reproduce the trained model's output,
  including loose tensors and private normalisation scales.
* VAE: the decoder must not collapse to the mean snapshot.
"""
from __future__ import annotations

import numpy as np
import pytest

from tr_sindy_app import ml_models

torch = pytest.importorskip("torch")


def _taylor_green(n_t=6, n=24, nu=1e-3, L=0.1, U=0.05):
    """Decaying Taylor-Green vortex on [0, L]^2: an exact Navier-Stokes solution."""
    k = 2 * np.pi / L
    T = 0.5 * L / U
    t = np.linspace(0, T, n_t)
    x = (np.arange(n) + 0.5) / n * L
    X, Y = np.meshgrid(x, x)
    u = np.stack([U * np.cos(k * X) * np.sin(k * Y) * np.exp(-2 * nu * k * k * ti) for ti in t])
    v = np.stack([-U * np.sin(k * X) * np.cos(k * Y) * np.exp(-2 * nu * k * k * ti) for ti in t])
    return u.astype(np.float32), v.astype(np.float32), L, T


def test_pinn_recovers_taylor_green():
    ml_models.set_seed(0)
    u, v, L, T = _taylor_green()
    nt, n, _ = u.shape
    net = ml_models.PINNFlowNet(hidden=48, layers=3, nu=1e-3, lr=3e-3, device="cpu", n_fourier=16, sigma=1.0)
    net.set_scales(L, L, T)
    ti, yi, xi = np.meshgrid(np.arange(nt), np.arange(n), np.arange(n), indexing="ij")
    ti, yi, xi = ti.ravel(), yi.ravel(), xi.ravel()
    col = lambda a: torch.tensor(a.reshape(-1, 1), dtype=torch.float32)  # noqa: E731
    xn, yn, tn = col((xi + 0.5) / n), col((yi + 0.5) / n), col(ti / max(nt - 1, 1))
    net.fit(xn, yn, tn, col(u[ti, yi, xi]), col(v[ti, yi, xi]), steps=600, lambda_pde=0.1,
            batch_size=1024, n_colloc=512)
    pu, pv, _ = net.predict(xn, yn, tn)
    err = np.sqrt(np.mean((pu.ravel() - u[ti, yi, xi]) ** 2 + (pv.ravel() - v[ti, yi, xi]) ** 2))
    ref = np.sqrt(np.mean(u**2 + v**2))
    assert err / ref < 0.2, f"PINN relative error {err / ref:.3f}"
    res = net.pde_residual_rms()
    assert res["continuity_rms"] < 0.5 and res["momentum_rms"] < 0.5, res
    u_rms = float(np.sqrt(np.mean(u**2 + v**2)))  # U_ref is the RMS measured speed
    assert net.reynolds == pytest.approx(u_rms * L / 1e-3, rel=0.05)


def test_deeponet_checkpoint_roundtrip(tmp_path):
    ml_models.set_seed(0)
    rng = np.random.default_rng(0)
    U_s = rng.normal(size=(200, 8)).astype(np.float32) * 0.1
    Y_q = rng.uniform(size=(200, 2)).astype(np.float32)
    S = np.stack([U_s[:, 0] * Y_q[:, 0], U_s[:, 1] * Y_q[:, 1]], axis=1)
    dn = ml_models.DeepONet(n_sensors=8, trunk_in=2, hidden=16, out_dim=2, device="cpu",
                            n_fourier=4, sensor_components=2)
    dn.fit(U_s, Y_q, S, epochs=5, batch_size=64)
    with torch.no_grad():
        dn.bias.fill_(0.123)  # loose parameter must survive the round trip
    path = str(tmp_path / "dn.pt")
    ml_models.export_model(dn, path, formats=("pt",))
    dn2, info = ml_models.load_exported_model(path, device="cpu")
    assert dn2.sensor_components == 2 and dn2.n_fourier == 4
    np.testing.assert_allclose(dn.predict(U_s, Y_q), dn2.predict(U_s, Y_q), rtol=1e-5, atol=1e-7)


def test_vae_does_not_collapse_to_mean():
    ml_models.set_seed(0)
    rng = np.random.default_rng(1)
    base = rng.normal(size=(4, 200)).astype(np.float32)
    w = rng.normal(size=(24, 4)).astype(np.float32)
    snaps = w @ base  # 24 distinct snapshots on a 4-D manifold
    vae = ml_models.FlowVAE(latent_dim=4, hidden=64, beta=1.0, lr=2e-3, epochs=300, device="cpu")
    vae.fit(snaps, batch_size=8)
    rec = vae.reconstruct(snaps)
    err = np.sqrt(np.mean((rec - snaps) ** 2))
    mean_err = np.sqrt(np.mean((snaps - snaps.mean(0)) ** 2))
    assert err < 0.5 * mean_err, f"VAE reconstruction {err:.3f} vs mean-field {mean_err:.3f}"
