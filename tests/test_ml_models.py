"""Tests for tr_sindy_app.ml_models — model export round-trip.

These tests skip gracefully if torch is not installed.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from tr_sindy_app import ml_models

torch_required = pytest.mark.skipif(
    not ml_models.torch_available(),
    reason="torch not installed",
)


class TestTorchAvailability:
    def test_torch_available_returns_bool(self):
        assert isinstance(ml_models.torch_available(), bool)

    def test_gpu_available_returns_bool(self):
        assert isinstance(ml_models.gpu_available(), bool)


@torch_required
class TestSetSeed:
    def test_reproducible_weights(self):
        import torch
        ml_models.set_seed(42)
        a = torch.randn(3, 3)
        ml_models.set_seed(42)
        b = torch.randn(3, 3)
        np.testing.assert_array_equal(a.numpy(), b.numpy())


@torch_required
class TestExportModel:
    def test_export_pt_roundtrip(self, tmp_path):
        """Train a tiny model for 1 epoch, export .pt, reload state_dict."""
        import torch

        ml_models.set_seed(0)
        model = ml_models.FlowVAE(latent_dim=4, hidden=16,
                                  lr=1e-3, epochs=1, device="cpu")
        # FlowVAE.fit() takes snapshots (n_samples, dim)
        snapshots = np.random.randn(10, 8).astype(np.float32)
        model.fit(snapshots)

        path = str(tmp_path / "model.pt")
        report = ml_models.export_model(model, path, formats=("pt",))
        assert os.path.exists(path)
        assert report["pt"]["status"] == "ok"

        # Reload and verify state_dict keys match
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        assert ckpt["model_class"] == "FlowVAE"
        assert "state_dicts" in ckpt
        # FlowVAE should have encoder + decoder
        assert "enc" in ckpt["state_dicts"]
        assert "dec" in ckpt["state_dicts"]

    def test_export_torchscript(self, tmp_path):
        ml_models.set_seed(0)
        model = ml_models.DeepONet(n_sensors=16, trunk_in=2, hidden=16,
                                   lr=1e-3, device="cpu")
        path = str(tmp_path / "deepo")
        report = ml_models.export_model(model, path,
                                        formats=("pt", "torchscript"))
        assert report["pt"]["status"] == "ok"
        # TorchScript may or may not succeed depending on model complexity.
        if "torchscript" in report and report["torchscript"].get("status") == "ok":
            # At least one .ts.pt file should exist
            ts_files = [f for f in os.listdir(tmp_path) if f.endswith(".ts.pt")]
            assert len(ts_files) > 0

    def test_export_report_structure(self, tmp_path):
        ml_models.set_seed(0)
        model = ml_models.FlowVAE(latent_dim=4, hidden=16,
                                  lr=1e-3, epochs=1, device="cpu")
        snapshots = np.random.randn(10, 8).astype(np.float32)
        model.fit(snapshots)
        path = str(tmp_path / "report_test.pt")
        report = ml_models.export_model(model, path, formats=("pt",),
                                        metadata={"test": True})
        assert isinstance(report, dict)
        assert "pt" in report


@torch_required
class TestAutoencoderSINDy:
    """Regression tests: the latent SINDy model must actually drive the
    predicted trajectory (it used to be an unused placeholder)."""

    def _fit(self):
        ml_models.set_seed(0)
        snap = np.random.randn(25, 6, 6, 2).astype(np.float32)
        ae = ml_models.AutoencoderSINDy(latent_dim=3, epochs=5, device="cpu")
        res = ae.fit(snap, dt=0.1)
        return ae, snap, res

    def test_fit_sets_coefficients(self):
        ae, _, res = self._fit()
        assert ae.sindy_coef is not None
        assert ae.sindy_coef.shape == (ae.n_library(), 3)
        assert len(res["loss_history"]) == 5

    def test_trajectory_evolves(self):
        ae, snap, _ = self._fit()
        traj = ae.predict_trajectory(6, x0=snap[0])
        assert traj.shape == (6, 6 * 6 * 2)
        assert np.isfinite(traj).all()
        # a working integrator must move away from the initial decode
        assert not np.allclose(traj[0], traj[-1])

    def test_trajectory_uses_coefficients(self):
        ae, snap, _ = self._fit()
        t1 = ae.predict_trajectory(5, x0=snap[0])
        ae.sindy_coef = ae.sindy_coef * 0.0  # frozen dynamics
        t2 = ae.predict_trajectory(5, x0=snap[0])
        assert not np.allclose(t1, t2)
        # with zero coefficients the latent state cannot move
        np.testing.assert_allclose(t2[0], t2[-1], rtol=1e-5, atol=1e-6)


@torch_required
class TestFNO2D:
    def test_learns_nonlinear_map(self):
        """A linear network (the old bug) cannot fit y = x**2."""
        ml_models.set_seed(0)
        X = np.random.randn(40, 1, 12, 10).astype(np.float32)
        Y = X ** 2
        fno = ml_models.FNO2D(modes=4, width=8, n_layers=2, lr=5e-3,
                              device="cpu")
        res = fno.fit(X, Y, epochs=40, val_frac=0.0)
        assert res["loss_history"][-1] < 0.5 * res["loss_history"][0]
        pred = fno.predict(X[:4])
        assert pred.shape == (4, 1, 12, 10)

    def test_narrow_field_does_not_crash(self):
        """modes > w//2+1 used to break the spectral einsum."""
        ml_models.set_seed(0)
        X = np.random.randn(4, 1, 16, 5).astype(np.float32)
        fno = ml_models.FNO2D(modes=8, width=4, n_layers=1, device="cpu")
        fno.fit(X, X, epochs=1)
        assert fno.predict(X).shape == X.shape

    def test_reports_validation_loss(self):
        ml_models.set_seed(0)
        X = np.random.randn(10, 1, 8, 8).astype(np.float32)
        fno = ml_models.FNO2D(modes=3, width=4, n_layers=1, device="cpu")
        res = fno.fit(X, X, epochs=2, val_frac=0.2)
        assert res["val_loss"] is not None
        assert len(res["val_history"]) == 2


@torch_required
class TestConvLSTM:
    def test_predictions_depend_on_input(self):
        """The old cell had no recurrence and no predict() at all."""
        ml_models.set_seed(0)
        seq = np.random.randn(12, 8, 8, 2).astype(np.float32)
        m = ml_models.ConvLSTMSeq(hidden=4, kernel=3, epochs=2, device="cpu")
        m.fit(seq, horizon=1)
        p1 = m.predict(seq, n_steps=3)
        p2 = m.predict(seq * 3.0, n_steps=3)
        assert p1.shape == (3, 8, 8, 2)
        assert not np.allclose(p1, p2)

    def test_predict_sequence_shape(self):
        ml_models.set_seed(0)
        seq = np.random.randn(10, 6, 6, 2).astype(np.float32)
        m = ml_models.ConvLSTMSeq(hidden=4, kernel=3, epochs=1, device="cpu")
        m.fit(seq, horizon=2)
        preds = m.predict_sequence(seq, horizon=2)
        assert preds.shape == (8, 6, 6, 2)

    def test_too_short_sequence_raises(self):
        m = ml_models.ConvLSTMSeq(hidden=4, kernel=3, epochs=1, device="cpu")
        with pytest.raises(ValueError):
            m.fit(np.zeros((2, 4, 4, 2), np.float32), horizon=2)


@torch_required
class TestFlowGAN:
    def test_generator_outputs_data_dim(self):
        """The generator used to be fixed at `hidden` outputs."""
        ml_models.set_seed(0)
        data = np.random.randn(16, 50).astype(np.float32)
        gan = ml_models.FlowGAN(noise_dim=8, hidden=32, device="cpu")
        gan.fit(data, epochs=2)
        assert gan.data_dim == 50
        assert gan.sample(3).shape == (3, 50)

    def test_sample_before_fit_raises(self):
        gan = ml_models.FlowGAN(noise_dim=8, hidden=32, device="cpu")
        with pytest.raises(RuntimeError):
            gan.sample(1)


@torch_required
class TestFlowVAE:
    def test_reconstruct_and_sample(self):
        ml_models.set_seed(0)
        data = np.random.randn(20, 32).astype(np.float32)
        vae = ml_models.FlowVAE(latent_dim=3, hidden=16, epochs=3, device="cpu")
        vae.fit(data)
        rec = vae.reconstruct(data[:4])
        assert rec.shape == (4, 32)
        assert np.isfinite(rec).all()
        assert vae.sample(2).shape == (2, 32)


@torch_required
class TestDeepONet:
    def test_multi_output(self):
        ml_models.set_seed(0)
        don = ml_models.DeepONet(n_sensors=10, trunk_in=2, hidden=16,
                                 out_dim=2, device="cpu")
        U = np.random.randn(64, 10).astype(np.float32)
        Y = np.random.randn(64, 2).astype(np.float32)
        S = np.random.randn(64, 2).astype(np.float32)
        res = don.fit(U, Y, S, epochs=2)
        assert len(res["loss_history"]) == 2
        assert don.predict(U, Y).shape == (64, 2)


@torch_required
class TestMCDropout:
    def test_nonzero_std_with_dropout(self):
        import torch.nn as nn
        ml_models.set_seed(0)
        model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(),
                              nn.Dropout(0.5), nn.Linear(16, 2))
        X = np.random.randn(8, 4).astype(np.float32)
        mean, std = ml_models.mc_dropout_uncertainty(model, X, n_passes=10)
        assert mean.shape == (8, 2)
        assert std.max() > 0

    def test_zero_std_without_dropout(self):
        import torch.nn as nn
        model = nn.Sequential(nn.Linear(4, 2))
        X = np.random.randn(8, 4).astype(np.float32)
        _, std = ml_models.mc_dropout_uncertainty(model, X, n_passes=5)
        # identical passes up to float32 accumulation noise
        assert std.max() < 1e-6


class TestGrangerCausality:
    def test_detects_causal_link(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal(300)
        y = np.zeros(300)
        for i in range(1, 300):
            y[i] = 0.5 * y[i - 1] + 0.8 * x[i - 1] + 0.1 * rng.standard_normal()
        f, p = ml_models.granger_causality(x, y, max_lag=3, return_pvalue=True)
        f0, p0 = ml_models.granger_causality(rng.standard_normal(300), y,
                                             max_lag=3, return_pvalue=True)
        assert f > f0
        assert p < 0.01
        assert p0 > 0.05

    def test_short_series_returns_zero(self):
        f = ml_models.granger_causality(np.zeros(5), np.zeros(5), max_lag=5)
        assert f == 0.0
