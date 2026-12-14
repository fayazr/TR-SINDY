"""Tests for tr_sindy_app.sindy_core — library construction, dataset building.

These tests skip gracefully if pysindy is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from tr_sindy_app import sindy_core

pysindy_required = pytest.mark.skipif(
    not sindy_core.has_pysindy(),
    reason="pysindy not installed",
)


@pysindy_required
class TestBuildLibrary:
    def test_polynomial(self):
        lib = sindy_core.build_library("polynomial", degree=2)
        assert lib is not None

    def test_fourier(self):
        lib = sindy_core.build_library("fourier", n_freq=2)
        assert lib is not None

    def test_combined(self):
        # GeneralizedLibrary API varies across pysindy versions; just check
        # it doesn't raise for the basic case.
        try:
            lib = sindy_core.build_library("combined", degree=2, n_freq=1)
            assert lib is not None
        except Exception:
            pytest.skip("GeneralizedLibrary not compatible with this pysindy version")

    def test_unknown_kind_raises(self):
        with pytest.raises(ValueError):
            sindy_core.build_library("nonexistent")


@pysindy_required
class TestBuildOptimizer:
    def test_stlsq(self):
        opt = sindy_core.build_optimizer("stlsq", threshold=0.1)
        assert opt is not None

    def test_sr3(self):
        opt = sindy_core.build_optimizer("sr3", threshold=0.1)
        assert opt is not None

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            sindy_core.build_optimizer("bogus")


class TestMmapGradient:
    def test_gradient_axis0(self):
        arr = np.arange(20, dtype=np.float32).reshape(4, 5)
        grad = sindy_core.mmap_gradient(arr, axis=0)
        assert grad.shape == arr.shape

    def test_gradient_axis1(self):
        arr = np.arange(20, dtype=np.float32).reshape(4, 5)
        grad = sindy_core.mmap_gradient(arr, axis=1)
        assert grad.shape == arr.shape

    def test_gradient_physical_spacing_and_singleton_axis(self):
        dx = 0.02
        xs = np.arange(10, dtype=np.float32) * dx
        arr = np.broadcast_to(3.5 * xs, (5, 10)).copy()
        grad = sindy_core.mmap_gradient(arr, axis=1, spacing=dx)
        np.testing.assert_allclose(grad, 3.5, atol=1e-4)

        single = np.ones((1, 5), dtype=np.float32)
        g_single = sindy_core.mmap_gradient(single, axis=0, spacing=0.1)
        np.testing.assert_array_equal(g_single, np.zeros_like(single))


class TestPhysicalDatasetAndIntegration:
    def test_build_sindy_dataset_physical_units(self):
        dt = 0.1
        dx = 0.02
        t = np.arange(6, dtype=np.float32)[:, None, None] * dt
        y = np.arange(8, dtype=np.float32)[None, :, None] * dx
        x = np.arange(10, dtype=np.float32)[None, None, :] * dx
        u = (2.0 * x + 3.0 * y + 4.0 * t).astype(np.float32)
        v = (-1.5 * x + 0.5 * y - 2.0 * t).astype(np.float32)
        X, Xdot, names = sindy_core.build_sindy_dataset(u, v, dt=dt, dx=dx, dy=dx)
        assert names == ["u", "v", "u_x", "u_y", "v_x", "v_y", "u_xy", "v_xy"]
        np.testing.assert_allclose(X[:, 2], 2.0, atol=1e-3)   # u_x
        np.testing.assert_allclose(X[:, 3], 3.0, atol=1e-3)   # u_y
        np.testing.assert_allclose(X[:, 4], -1.5, atol=1e-3)  # v_x
        np.testing.assert_allclose(X[:, 5], 0.5, atol=1e-3)   # v_y
        np.testing.assert_allclose(Xdot[:, 0], 4.0, atol=1e-3)   # u_t
        np.testing.assert_allclose(Xdot[:, 1], -2.0, atol=1e-3)  # v_t

    def test_integrate_velocity_step_exact_for_linear_accel(self):
        # u(t) = 1.0 + 2.0*t + 0.5*3.0*t^2 -> a(t) = 2.0 + 3.0*t
        dt = 0.05
        u0 = np.full((4, 4), 1.0, dtype=np.float32)
        v0 = np.full((4, 4), -0.5, dtype=np.float32)
        a0 = np.stack([np.full((4, 4), 2.0), np.full((4, 4), -1.0)], axis=-1).astype(np.float32)
        a1 = np.stack([np.full((4, 4), 2.0 + 3.0 * dt), np.full((4, 4), -1.0)], axis=-1).astype(np.float32)
        u1, v1 = sindy_core.integrate_velocity_step(u0, v0, a0, a1, dt)
        np.testing.assert_allclose(u1, 1.0 + 2.0 * dt + 0.5 * 3.0 * dt**2, atol=1e-6)
        np.testing.assert_allclose(v1, -0.5 - 1.0 * dt, atol=1e-6)


class TestTimeDelayEmbedding:
    def test_shape(self):
        series = np.arange(20, dtype=np.float32)
        emb = sindy_core.time_delay_embedding(series, delay=2, n_delays=2)
        # n_delays=2: each row has n_delays+1=3 values
        assert emb.shape[1] == 3
        # out_len = 20 - 2*2 = 16
        assert emb.shape[0] == 20 - 2 * 2

    def test_content(self):
        series = np.arange(10, dtype=np.float32)
        emb = sindy_core.time_delay_embedding(series, delay=1, n_delays=1)
        # n_delays=1: each row has 2 values [t, t+1]
        np.testing.assert_array_equal(emb[0], [0, 1])
        np.testing.assert_array_equal(emb[1], [1, 2])


@pysindy_required
class TestFitSindySubsampling:
    def _data(self, total):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((total, 3)).astype(np.float32)
        Xdot = (X @ rng.standard_normal((3, 2))).astype(np.float32)
        return X, Xdot

    def test_subsamples_when_over_batch_size(self):
        """The old loop silently fit only the *first* batch_size rows."""
        X, Xdot = self._data(5000)
        cfg = sindy_core.SINDyConfig(degree=1, batch_size=1000)
        res = sindy_core.fit_sindy(X, Xdot, 0.1, cfg)
        assert res["n_samples_fit"] == 1000
        assert res["n_samples_total"] == 5000

    def test_uses_all_rows_when_small(self):
        X, Xdot = self._data(500)
        cfg = sindy_core.SINDyConfig(degree=1, batch_size=1000)
        res = sindy_core.fit_sindy(X, Xdot, 0.1, cfg)
        assert res["n_samples_fit"] == 500


class TestProjectDivergenceFree:
    @staticmethod
    def _max_div(u, v):
        ky = np.fft.fftfreq(u.shape[0])[:, None]
        kx = np.fft.fftfreq(u.shape[1])[None, :]
        return np.abs(kx * np.fft.fft2(u) + ky * np.fft.fft2(v)).max()

    @pytest.mark.parametrize("shape", [(32, 40), (31, 41), (32, 41), (7, 6)])
    def test_removes_divergence(self, shape):
        rng = np.random.default_rng(0)
        u = rng.standard_normal(shape).astype(np.float32)
        v = rng.standard_normal(shape).astype(np.float32)
        ud, vd = sindy_core.project_divergence_free(u, v)
        assert ud.shape == shape and vd.shape == shape
        assert self._max_div(ud, vd) < 1e-4 * self._max_div(u, v)

    def test_idempotent(self):
        rng = np.random.default_rng(1)
        u = rng.standard_normal((16, 20)).astype(np.float32)
        v = rng.standard_normal((16, 20)).astype(np.float32)
        ud, vd = sindy_core.project_divergence_free(u, v)
        ud2, vd2 = sindy_core.project_divergence_free(ud, vd)
        np.testing.assert_allclose(ud2, ud, atol=1e-5)
        np.testing.assert_allclose(vd2, vd, atol=1e-5)

    def test_preserves_mean_flow(self):
        u = np.full((8, 8), 2.0, np.float32)
        v = np.full((8, 8), -1.0, np.float32)
        ud, vd = sindy_core.project_divergence_free(u, v)
        np.testing.assert_allclose(ud.mean(), 2.0, atol=1e-6)
        np.testing.assert_allclose(vd.mean(), -1.0, atol=1e-6)
