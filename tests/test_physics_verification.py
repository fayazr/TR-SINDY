"""Analytic ground-truth verification tests for TR-SINDy physics & units (Pass 2)."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from tr_sindy_app import analysis, optical_flow, quality, sindy_core
from tr_sindy_app.bridge import plots


def _make_translating_video(path: str, shift_px: float = 2.0, n_frames: int = 8, fps: float = 20.0) -> None:
    """Create a synthetic textured video translating rightward at `shift_px` px/frame."""
    h, w = 64, 80
    rng = np.random.default_rng(7)
    base = cv2.GaussianBlur(rng.uniform(40, 220, size=(h, w + 40)).astype(np.float32), (7, 7), 1.5)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    try:
        for i in range(n_frames):
            x0 = int(round(i * shift_px))
            crop = np.clip(base[:, x0 : x0 + w], 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()


def test_optical_flow_physical_velocity_and_fb_warp(tmp_path):
    """Translating texture at dx=2 px/frame, mpp=0.005 m/px, fps=20 -> u = 0.20 m/s."""
    vid = str(tmp_path / "shift.avi")
    shift_px, mpp, fps = 2.0, 0.005, 20.0
    _make_translating_video(vid, shift_px=shift_px, n_frames=6, fps=fps)

    mmaps = {
        "u": str(tmp_path / "u.dat"),
        "v": str(tmp_path / "v.dat"),
        "frames": str(tmp_path / "f.dat"),
    }
    cfg = optical_flow.FlowConfig(backend="farneback", compute_quality=True)
    res = optical_flow.process_video(vid, [0, 0, 80, 64], mpp, cfg, mmaps)
    assert res["frames"] >= 4
    u = np.memmap(mmaps["u"], dtype=np.float32, mode="r", shape=(res["frames"], 64, 80))
    v = np.memmap(mmaps["v"], dtype=np.float32, mode="r", shape=(res["frames"], 64, 80))
    # Interior away from borders should match expected physical velocity -shift_px * mpp * fps
    # (window shifts right in base -> texture moves left in frame, so u < 0)
    expected_u = -shift_px * mpp * fps
    mean_u = float(np.mean(u[1:, 12:-12, 12:-12]))
    mean_v = float(np.mean(v[1:, 12:-12, 12:-12]))
    assert abs(mean_u - expected_u) < 0.04
    assert abs(mean_v) < 0.02

    # FB-warp consistency on a known uniform shift
    h, w = 64, 64
    rng = np.random.default_rng(11)
    img0 = cv2.GaussianBlur(rng.uniform(30, 230, (h, w)).astype(np.float32), (5, 5), 1.2).astype(np.uint8)
    M = np.float32([[1, 0, 2.0], [0, 1, -1.0]])
    img1 = cv2.warpAffine(img0, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    fwd = optical_flow.farneback(img0, img1)
    fb_err = optical_flow.forward_backward_error(img0, img1, fwd)
    assert float(np.median(fb_err[10:-10, 10:-10])) < 0.25


def test_sindy_physical_derivatives_and_trapezoidal_integration():
    """Verify dx/dy/dt finite differences and 2nd-order trapezoidal velocity integration."""
    n, h, w = 6, 12, 14
    dt, dx, dy = 0.05, 0.02, 0.03
    t = np.arange(n, dtype=np.float64)[:, None, None] * dt
    y = np.arange(h, dtype=np.float64)[None, :, None] * dy
    x = np.arange(w, dtype=np.float64)[None, None, :] * dx

    # Linear + bilinear field: exact for 2nd-order central differences
    u = (1.5 * x - 2.0 * y + 0.8 * x * y + 3.0 * t).astype(np.float32)
    v = (-0.5 * x + 4.0 * y - 1.2 * x * y - 2.5 * t).astype(np.float32)

    X, Xdot, names = sindy_core.build_sindy_dataset(u, v, dt=dt, dx=dx, dy=dy)
    assert names == ["u", "v", "u_x", "u_y", "v_x", "v_y", "u_xy", "v_xy"]

    X_grid = X.reshape(n, h, w, 8)
    Xdot_grid = Xdot.reshape(n, h, w, 2)
    # Interior checks
    sl = (slice(1, -1), slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(X_grid[sl][..., 2], (1.5 + 0.8 * y)[0:1, 1:-1, 0:1] * np.ones((n - 2, h - 2, w - 2)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(X_grid[sl][..., 6], 0.8, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(X_grid[sl][..., 7], -1.2, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(Xdot_grid[sl][..., 0], 3.0, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(Xdot_grid[sl][..., 1], -2.5, rtol=1e-4, atol=1e-4)

    # Trapezoidal rule is exact for quadratic velocity u(t) = u0 + a0*t + 0.5*j*t^2
    u0 = np.full((8, 8), 1.2, dtype=np.float32)
    v0 = np.full((8, 8), -0.4, dtype=np.float32)
    a0 = np.stack([np.full((8, 8), 2.0), np.full((8, 8), -1.0)], axis=-1).astype(np.float32)
    j_u, j_v = 6.0, -4.0
    a1 = np.stack([np.full((8, 8), 2.0 + j_u * dt), np.full((8, 8), -1.0 + j_v * dt)], axis=-1).astype(np.float32)
    u1, v1 = sindy_core.integrate_velocity_step(u0, v0, a0, a1, dt)
    np.testing.assert_allclose(u1, 1.2 + 2.0 * dt + 0.5 * j_u * dt**2, rtol=1e-5)
    np.testing.assert_allclose(v1, -0.4 - 1.0 * dt + 0.5 * j_v * dt**2, rtol=1e-5)


def test_analysis_kinematics_pod_dmd_spectra_stats():
    """Analytic ground truth for vorticity, divergence, strain, POD, DMD, spectra, Re/TI/KE."""
    h, w = 32, 32
    dx = dy = 0.01  # 1 cm/px
    y = np.arange(h)[:, None] * dy
    x = np.arange(w)[None, :] * dx

    # 1. Vorticity & divergence with physical dx, dy
    omega = 5.0  # rad/s
    u_rot = -omega * y * np.ones_like(x)
    v_rot = omega * x * np.ones_like(y)
    np.testing.assert_allclose(analysis.vorticity(u_rot, v_rot, dx=dx, dy=dy)[2:-2, 2:-2], 2.0 * omega, rtol=1e-6)
    np.testing.assert_allclose(analysis.divergence(u_rot, v_rot, dx=dx, dy=dy)[2:-2, 2:-2], 0.0, atol=1e-6)

    # 2. Pure shear strain rate: u = gamma * y, v = 0 -> |S| = |gamma|
    gamma = 7.5
    u_sh = gamma * y * np.ones_like(x)
    v_sh = np.zeros((h, w))
    sr = analysis.strain_rate(u_sh, v_sh, dx=dx, dy=dy)
    np.testing.assert_allclose(sr["Sxy"][2:-2, 2:-2], 0.5 * gamma, rtol=1e-6)
    np.testing.assert_allclose(sr["magnitude"][2:-2, 2:-2], abs(gamma), rtol=1e-6)

    # 3. POD rank-1 mode captures 100% energy
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    phi = np.sin(2 * np.pi * x / (w * dx)) * np.cos(2 * np.pi * y / (h * dy))
    stack = np.sin(t)[:, None, None] * phi[None, :, :]
    pod = analysis.pod_decompose(stack, n_modes=3)
    assert pod["energy_fraction"][0] > 0.9999

    # 4. DMD continuous-time eigenvalue recovers sigma ± i*omega on a rank-2 traveling wave
    dt = 0.05
    sigma, freq_rad = -0.3, 4.0
    t_dmd = np.arange(24) * dt
    phi2 = np.cos(2 * np.pi * x / (w * dx)) * np.sin(2 * np.pi * y / (h * dy))
    dmd_stack = (
        (np.exp(sigma * t_dmd) * np.cos(freq_rad * t_dmd))[:, None, None] * phi[None, :, :]
        + (np.exp(sigma * t_dmd) * np.sin(freq_rad * t_dmd))[:, None, None] * phi2[None, :, :]
    )
    dmd = analysis.dmd_decompose(dmd_stack, n_modes=2, dt=dt)
    ct = dmd["ct_eigenvalues"]
    assert np.min(np.abs(np.real(ct) - sigma)) < 1e-3
    assert np.min(np.abs(np.abs(np.imag(ct)) - freq_rad)) < 1e-3

    # 5. Parseval energy spectrum & peak wavenumber
    k0 = 4.0 / (w * dx)  # 4 cycles across domain
    u_wave = 2.0 * np.cos(2 * np.pi * k0 * x) * np.ones((h, 1))
    v_wave = np.zeros((h, w))
    sp = analysis.energy_spectrum(u_wave, v_wave, dx=dx, dy=dy)
    peak_k = sp["k"][int(np.argmax(sp["E"]))]
    assert abs(peak_k - k0) < 1.5 / (w * dx)
    # Direct Parseval identity on spatial_spectrum
    ssp = analysis.spatial_spectrum(u_wave, dx=dx, dy=dy)
    np.testing.assert_allclose(np.sum(ssp["power2d"]), np.mean(u_wave**2), rtol=1e-10)

    # 6. Turbulence stats & KE
    u_turb = np.full((16, 16), 2.0) + np.where(np.arange(16)[None, :] % 2 == 0, 0.2, -0.2)
    v_turb = np.zeros((16, 16))
    st = analysis.turbulence_statistics(u_turb, v_turb, nu=1e-5, length_scale=0.1)
    assert st["u_rms"] == pytest.approx(0.2, rel=1e-6)
    assert st["reynolds_number"] == pytest.approx(0.2 * 0.1 / 1e-5, rel=1e-6)
    assert st["turbulence_intensity"] == pytest.approx(0.2 / 2.0, rel=1e-6)
    ke = analysis.kinetic_energy(u_turb, v_turb)
    assert float(np.mean(ke)) == pytest.approx(0.5 * (2.0**2 + 0.2**2), rel=1e-6)


def test_quality_laplacian_noise_and_quiver_scaling(tmp_path):
    """Verify Laplacian noise estimator and quiver scaling across 4 decades of mpp."""
    rng = np.random.default_rng(123)
    sigma_true = 0.25
    noise_field = rng.normal(0.0, sigma_true, size=(128, 128))
    est = quality.estimate_noise(noise_field)
    assert abs(est["noise_sigma"] - sigma_true) / sigma_true < 0.12

    # Signal + noise SNR check
    yy, xx = np.mgrid[0:128, 0:128]
    signal = 5.0 * np.sin(2 * np.pi * xx / 64.0)
    est_sig = quality.estimate_noise(signal + noise_field)
    assert est_sig["snr_db"] > 15.0

    # Quiver physical scaling across multiple mpp values
    frame = np.full((32, 32), 128, dtype=np.uint8)
    u = np.full((32, 32), 0.5, dtype=np.float32)
    v = np.full((32, 32), -0.2, dtype=np.float32)
    for mpp in (1e-5, 1e-3, 1e-1):
        out = str(tmp_path / f"q_{mpp}.png")
        res = plots.render_quiver(out, frame, u, v, u * 0.9, v * 0.9, mpp=mpp, frame_idx=0, scale=1.0)
        assert os.path.exists(res["png"])
        assert np.isfinite(res["legend"]["lo"]) and np.isfinite(res["legend"]["hi"])
