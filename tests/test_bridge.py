"""Tests for the TR-SINDy JSON-RPC bridge (direct, stdio, and TCP)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from tr_sindy_app.bridge import SindyBridge, SindySession, serve_tcp


def _make_synthetic_video(path: str, n_frames: int = 12, w: int = 64, h: int = 48) -> str:
    """Create a small synthetic moving-vortex/blob MP4 video using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 15.0, (w, h))
    assert writer.isOpened(), "Failed to open VideoWriter"
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for t in range(n_frames):
        cx = 16.0 + t * 2.5
        cy = 24.0 + 4.0 * np.sin(t * 0.4)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 7.0**2))
        waves = 0.25 * (np.sin(0.2 * xx - 0.3 * t) * np.cos(0.2 * yy) + 1.0)
        img = np.clip((0.7 * blob + 0.3 * waves) * 255.0, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        writer.write(bgr)
    writer.release()
    return path


@pytest.fixture
def sample_video(tmp_path):
    return _make_synthetic_video(str(tmp_path / "synthetic_flow.mp4"))


class TestBridgeHandlers:
    def test_full_pipeline_and_plots(self, sample_video, tmp_path):
        sess = SindySession(temp_dir=str(tmp_path / "sess"))
        try:
            # 1. Ping & settings
            ping = sess.dispatch("ping", {})
            assert ping["ok"] is True
            assert "farneback" in ping["backends"]

            s = sess.dispatch("save_settings", {"recent_count": 7})
            assert s["recent_count"] == 7

            # 2. Open video & ROI calibration
            vinfo = sess.dispatch("open_video", {"path": sample_video})
            assert vinfo["width"] == 64
            assert vinfo["height"] == 48
            assert os.path.isfile(vinfo["first_frame_png"])

            cal = sess.dispatch(
                "set_roi_calibration",
                {"roi_box": [4, 4, 60, 44], "calib_px": 56.0, "calib_m": 0.1},
            )
            assert cal["roi_box"] == [4, 4, 60, 44]
            assert cal["meters_per_pixel"] == pytest.approx(0.1 / 56.0)
            assert os.path.isfile(cal["preview_png"])

            # 3. Optical flow
            of = sess.dispatch(
                "run_optical_flow",
                {"backend": "farneback", "compute_quality": True},
            )
            assert of["frames"] >= 10
            assert len(of["speed_series"]) == of["frames"]
            assert os.path.isfile(of["preview_png"])

            # 4. SINDy fit & equations
            sf = sess.dispatch(
                "run_sindy",
                {"library": "polynomial", "degree": 2, "optimizer": "stlsq", "threshold": 0.05},
            )
            assert isinstance(sf["equations"], list)
            assert len(sf["equations"]) == 2
            eqs = sess.dispatch("get_equations", {})
            assert len(eqs["equations"]) == 2

            # 5. Prediction & error metrics (velocity reconstruction in m/s)
            pr = sess.dispatch("run_prediction", {})
            assert "rmse" in pr["overall"]
            assert "derivative_rmse" in pr["overall"]
            assert np.isfinite(pr["overall"]["rmse"])
            assert pr["per_frame_rmse"][0] == pytest.approx(0.0, abs=1e-6)
            assert len(pr["per_frame_rmse"]) == of["frames"]

            # 6. Cross-validation & model comparison
            cv_res = sess.dispatch("run_cross_validation", {"k": 3})
            assert len(cv_res["fold_rmses"]) == 3
            cmp_res = sess.dispatch("run_model_comparison", {})
            assert len(cmp_res["models"]) >= 2

            # 7. Field plots & analysis
            for kind in ("quiver", "contour", "heatmap", "stream", "vorticity", "strain", "divergence", "pod", "dmd"):
                res = sess.dispatch("render_plot", {"kind": kind, "frame_idx": 2})
                assert os.path.isfile(res["png"]), f"Plot {kind} did not create PNG"
                assert os.path.getsize(res["png"]) > 5000, f"Plot {kind} PNG unexpectedly tiny"
                if kind == "pod":
                    ef = res["energy_fraction"]
                    assert all(0.0 <= x <= 1.0001 for x in ef)
                    assert sum(ef) == pytest.approx(1.0, abs=1e-4)

            spec = sess.dispatch("render_plot", {"kind": "spectrum", "frame_idx": 2})
            assert len(spec["spatial_k"]) > 0
            assert len(spec["temporal_f"]) > 0
            assert np.isfinite(spec["kolmogorov_exponent"])

            stats = sess.dispatch("get_turbulence_stats", {"frame_idx": 2})
            assert "mean_ke" in stats
            assert "snr_db" in stats
            assert np.isfinite(stats["snr_db"])

            tbl = sess.dispatch("get_data_table", {"frame_idx": 2, "limit": 20})
            assert len(tbl["rows"]) <= 20
            assert "pred_u" in tbl["rows"][0]

            # 8. ML models (causal & ensemble work without torch)
            ml_list = sess.dispatch("get_ml_models", {})
            assert len(ml_list["models"]) == 12
            causal = sess.dispatch("run_ml_model", {"model_key": "causal", "params": {"max_lag": 2}})
            assert "granger_u_to_v" in causal["metrics"]
            ens = sess.dispatch("run_ml_model", {"model_key": "ensemble", "params": {"n_models": 2, "threshold": 0.05}})
            assert np.isfinite(ens["metrics"]["rmse"])
            assert os.path.isfile(ens["plot_png"])

            # 9. Export CSV, metadata, images, PDF
            csv_dir = str(tmp_path / "csv_out")
            sess.dispatch("export_data", {"kind": "csv", "path": csv_dir})
            assert len(os.listdir(csv_dir)) == of["frames"]

            meta_path = str(tmp_path / "meta.json")
            sess.dispatch("export_data", {"kind": "metadata", "path": meta_path})
            assert os.path.isfile(meta_path)

            pdf_path = str(tmp_path / "report.pdf")
            sess.dispatch("export_data", {"kind": "pdf", "path": pdf_path})
            assert os.path.isfile(pdf_path)

            # 10. Project save/load & presets
            presets = sess.dispatch("list_presets", {})
            assert len(presets["presets"]) >= 1
            proj_path = str(tmp_path / "demo.trsindy")
            saved = sess.dispatch("save_project", {"path": proj_path, "bundle_mmaps": True})
            assert os.path.isfile(saved["path"])
            loaded = sess.dispatch("load_project", {"path": saved["path"]})
            assert loaded["has_flow"] is True
        finally:
            sess.close()

    def test_unknown_method_returns_error(self):
        br = SindyBridge()
        try:
            resp = br.handle_request({"id": 7, "method": "no_such_method", "params": {}})
            assert resp["id"] == 7
            assert "error" in resp
            assert resp["error"]["type"] == "ValueError"
        finally:
            br.close()

    def test_encode_line_sanitizes_nan_and_inf(self):
        from tr_sindy_app.bridge.server import _encode_line

        line = _encode_line({"a": float("nan"), "b": [float("inf"), float("-inf"), 1.5]})
        parsed = json.loads(line)
        assert parsed == {"a": None, "b": [None, None, 1.5]}


class TestBridgeTransports:
    def test_stdio_round_trip(self):
        env = dict(os.environ)
        src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(
            [sys.executable, "-m", "tr_sindy_app.bridge"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(json.dumps({"id": 1, "method": "ping", "params": {}}) + "\n")
            proc.stdin.write(json.dumps({"id": 2, "method": "shutdown", "params": {}}) + "\n")
            proc.stdin.flush()

            line1 = proc.stdout.readline()
            line2 = proc.stdout.readline()
            r1 = json.loads(line1)
            r2 = json.loads(line2)
            assert r1["id"] == 1 and r1["result"]["ok"] is True
            assert r2["id"] == 2 and r2["result"]["ok"] is True
        finally:
            proc.wait(timeout=10)

    def test_tcp_round_trip(self):
        stop = threading.Event()
        port_holder: dict[str, int] = {}
        ready = threading.Event()

        def _on_ready(p: int) -> None:
            port_holder["port"] = p
            ready.set()

        th = threading.Thread(
            target=serve_tcp,
            kwargs={"host": "127.0.0.1", "port": 0, "stop_event": stop, "ready_cb": _on_ready},
            daemon=True,
        )
        th.start()
        assert ready.wait(timeout=5.0), "TCP bridge did not start in time"
        port = port_holder["port"]

        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
                sock.sendall((json.dumps({"id": 42, "method": "ping", "params": {}}) + "\n").encode())
                data = b""
                while b"\n" not in data:
                    data += sock.recv(4096)
                resp = json.loads(data.decode().strip())
                assert resp["id"] == 42
                assert resp["result"]["ok"] is True
                sock.sendall((json.dumps({"id": 43, "method": "shutdown", "params": {}}) + "\n").encode())
                time.sleep(0.05)
        finally:
            stop.set()
            th.join(timeout=5.0)

    def test_project_save_load_resets_and_restores_state(self, tmp_path):
        from tr_sindy_app.bridge.server import _encode_line

        # Verify strict JSON sanitization of NaN/Inf
        line = _encode_line({"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]})
        parsed = json.loads(line)
        assert parsed == {"a": None, "b": None, "c": [1.0, None]}

        vid = str(tmp_path / "proj_vid.avi")
        _make_synthetic_video(vid, n_frames=6)
        proj_path = str(tmp_path / "demo.trsindy")

        sess = SindySession(temp_dir=str(tmp_path / "s1"))
        try:
            sess.dispatch("open_video", {"path": vid})
            sess.dispatch("run_optical_flow", {"config": {"backend": "farneback"}})
            sess.dispatch("run_sindy", {"config": {"threshold": 0.05}})
            sess.dispatch("save_project", {"path": proj_path, "bundle_mmaps": True})
        finally:
            sess.close()

        sess2 = SindySession(temp_dir=str(tmp_path / "s2"))
        try:
            st = sess2.dispatch("load_project", {"path": proj_path})
            assert st["has_flow"] is True
            assert st["has_sindy"] is False
            assert st["has_prediction"] is False
            assert st["n_frames"] > 0
            assert st["video_info"]["filename"] == "proj_vid.avi"
        finally:
            sess2.close()

    def test_optical_flow_backends_multiscale_and_denoise(self, tmp_path):
        from tr_sindy_app import optical_flow as of

        rng = np.random.default_rng(42)
        base = cv2.GaussianBlur((rng.random((160, 200)) * 255).astype(np.uint8), (9, 9), 2.0)
        shifted = cv2.warpAffine(
            base, np.float32([[1, 0, 2.0], [0, 1, -1.0]]), (200, 160), borderMode=cv2.BORDER_REFLECT
        )
        img0 = base[16:144, 20:180]
        img1 = shifted[16:144, 20:180]

        for backend in ("farneback", "lucas_kanade", "tvl1"):
            fl = of.compute_pair(img0, img1, backend)
            assert fl.shape == (128, 160, 2)
            assert np.isfinite(fl).all()
            assert abs(fl[16:-16, 16:-16, 0].mean() - 2.0) < 0.25
            assert abs(fl[16:-16, 16:-16, 1].mean() + 1.0) < 0.25

        # Odd-dimension multiscale pyramid
        odd0 = cv2.resize(base, (257, 193))
        odd1 = cv2.warpAffine(
            odd0, np.float32([[1, 0, 3.0], [0, 1, -1.5]]), (257, 193), borderMode=cv2.BORDER_REFLECT
        )
        ms = of.compute_pair_multiscale(odd0, odd1, "lucas_kanade", levels=3)
        assert ms.shape == (193, 257, 2)
        assert np.isfinite(ms).all()

        # Even Gaussian/NLM kernels and out-of-bounds ROI clamp
        vid = _make_synthetic_video(str(tmp_path / "of_vid.avi"), n_frames=5, w=64, h=48)
        cfg = of.FlowConfig(
            backend="farneback",
            enable_gauss=True,
            gauss_ksize=4,
            enable_nlm=True,
            nlm_template=6,
            nlm_search=20,
            temporal_smoothing="moving",
            temporal_window=4,
        )
        mpaths = {k: str(tmp_path / f"{k}.dat") for k in ("u", "v", "frames")}
        meta = of.process_video(vid, (-5, -5, 100, 100), 0.01, cfg, mpaths)
        assert meta["roi_w"] == 64 and meta["roi_h"] == 48 and meta["frames"] >= 3

    def test_all_sindy_methods_libraries_optimizers_and_helmholtz(self):
        from tr_sindy_app import sindy_core as sc

        T, H, W = 10, 12, 12
        dt, dx, dy = 0.05, 0.01, 0.01
        t = np.arange(T)[:, None, None] * dt
        y = np.arange(H)[None, :, None] * dy
        x = np.arange(W)[None, None, :] * dx
        u = (np.sin(2 * np.pi * x / (W * dx)) * np.cos(2 * np.pi * y / (H * dy)) * np.exp(-0.5 * t)).astype(np.float32)
        v = (-np.cos(2 * np.pi * x / (W * dx)) * np.sin(2 * np.pi * y / (H * dy)) * np.exp(-0.5 * t)).astype(np.float32)
        X, Xdot, names = sc.build_sindy_dataset(u, v, dt=dt, dx=dx, dy=dy)

        for method in ("classical", "ensemble", "sindy_pi", "pde_find", "weak", "sindyc"):
            cfg = sc.SINDyConfig(method=method, degree=2, threshold=0.05, batch_size=1500)
            res = sc.fit_sindy(X, Xdot, dt, cfg, feature_names=names)
            pred = sc.predict_sindy(res["model"], X[:64], flip=False)
            assert pred.shape == (64, 2) and np.isfinite(pred).all()

        for lib in ("polynomial", "fourier", "combined", "custom", "trig"):
            cfg = sc.SINDyConfig(method="classical", library=lib, degree=2, threshold=0.05, batch_size=1500)
            res = sc.fit_sindy(X, Xdot, dt, cfg, feature_names=names)
            pred = sc.predict_sindy(res["model"], X[:64], flip=False)
            assert pred.shape == (64, 2) and np.isfinite(pred).all()

        for opt in ("stlsq", "sr3", "frols", "constrained_sr3"):
            cfg = sc.SINDyConfig(method="classical", optimizer=opt, degree=2, threshold=0.05, batch_size=1500)
            res = sc.fit_sindy(X, Xdot, dt, cfg, feature_names=names)
            pred = sc.predict_sindy(res["model"], X[:64], flip=False)
            assert pred.shape == (64, 2) and np.isfinite(pred).all()

        # Helmholtz divergence-free projection
        rng = np.random.default_rng(7)
        ur = rng.normal(size=(32, 32)).astype(np.float32)
        vr = rng.normal(size=(32, 32)).astype(np.float32)
        udf, vdf = sc.project_divergence_free(ur, vr)
        kx = np.fft.fftfreq(32)[None, :]
        ky = np.fft.fftfreq(32)[:, None]
        div_spec = float(np.max(np.abs(kx * np.fft.fft2(udf) + ky * np.fft.fft2(vdf))))
        assert div_spec < 1e-4

    def test_all_9_ml_models_and_export(self, sample_video, tmp_path):
        from tr_sindy_app import ml_models

        sess = SindySession(temp_dir=str(tmp_path / "ml_sess"))
        try:
            sess.dispatch("open_video", {"path": sample_video})
            sess.dispatch("run_optical_flow", {"backend": "farneback"})

            fast_params = {
                "pinn": {"hidden": 16, "layers": 2, "steps": 6, "n_samples": 64},
                "ae_sindy": {"latent_dim": 3, "hidden": 16, "epochs": 6},
                "fno": {"modes": 4, "width": 8, "n_layers": 2, "epochs": 4, "batch_size": 4},
                "deeponet": {"n_sensors": 16, "hidden": 16, "epochs": 5, "batch_size": 32},
                "convlstm": {"hidden": 8, "kernel": 3, "epochs": 4, "horizon": 1},
                "vae": {"latent_dim": 4, "hidden": 16, "epochs": 6, "batch_size": 4},
                "gan": {"noise_dim": 8, "hidden": 16, "epochs": 6, "batch_size": 4},
                "ensemble": {"n_models": 3, "threshold": 0.05},
                "causal": {"max_lag": 2},
            }

            torch_ok = ml_models.torch_available()
            for key, mparams in fast_params.items():
                if key not in ("ensemble", "causal") and not torch_ok:
                    continue
                res = sess.dispatch("run_ml_model", {"model_key": key, "params": mparams})
                assert res["model_key"] == key
                for mv in res["metrics"].values():
                    assert np.isfinite(mv), f"{key} metric non-finite: {res['metrics']}"
                if key == "ensemble":
                    assert res["metrics"]["mean_std"] > 0.0
                if key == "pinn" and torch_ok:
                    exp = sess.dispatch(
                        "export_ml_model",
                        {"path": str(tmp_path / "pinn_export.pt"), "formats": ["pt", "onnx"]},
                    )
                    assert exp["written"]["pt"]["status"] == "ok"
                    assert exp["written"]["onnx"]["net"]["status"] == "ok"
        finally:
            sess.close()

    def test_all_8_exports_and_nan_safe_plots(self, sample_video, tmp_path):
        from tr_sindy_app.bridge import plots

        # NaN-safe plot rendering
        nan_fld = np.full((16, 16), np.nan, dtype=np.float32)
        res_s = plots.render_scalar_field(str(tmp_path / "nan_s.png"), nan_fld, "NaN", "m/s", 0.01)
        assert np.isfinite(res_s["legend"]["lo"]) and np.isfinite(res_s["legend"]["hi"])

        sess = SindySession(temp_dir=str(tmp_path / "exp_sess"))
        try:
            sess.dispatch("open_video", {"path": sample_video})
            sess.dispatch("run_optical_flow", {"backend": "farneback"})
            sess.dispatch("run_sindy", {"degree": 2, "threshold": 0.05})
            sess.dispatch("run_prediction", {})

            targets = [
                ("csv", str(tmp_path / "csv_out")),
                ("hdf5", str(tmp_path / "out.h5")),
                ("netcdf", str(tmp_path / "out.nc")),
                ("parquet", str(tmp_path / "out.parquet")),
                ("metadata", str(tmp_path / "meta.json")),
                ("pdf", str(tmp_path / "report.pdf")),
                ("images", str(tmp_path / "img_out")),
                ("animation", str(tmp_path / "anim.mp4")),
            ]
            for kind, path in targets:
                out = sess.dispatch("export_data", {"kind": kind, "path": path})
                assert out["kind"] == kind
                assert os.path.exists(path)
        finally:
            sess.close()

    def test_ml_inference_video_standalone_and_field_export(self, sample_video, tmp_path):
        from tr_sindy_app import ml_models

        if not ml_models.torch_available():
            pytest.skip("PyTorch not installed in this environment")

        # 1. Train PINN on synthetic video, attach via use_last_ml_model,
        #    run video-backed inference, export .pt, and export inferred field.
        pt_path = str(tmp_path / "pinn_surrogate.pt")
        sess = SindySession(temp_dir=str(tmp_path / "infer_vid_sess"))
        try:
            sess.dispatch("open_video", {"path": sample_video})
            sess.dispatch("run_optical_flow", {"backend": "farneback"})
            sess.dispatch(
                "run_ml_model",
                {"model_key": "pinn", "params": {"hidden": 16, "layers": 2, "steps": 6, "n_samples": 64}},
            )
            sess.dispatch("export_ml_model", {"path": pt_path, "formats": ["pt"]})
            assert os.path.isfile(pt_path)

            attached = sess.dispatch("use_last_ml_model", {})
            assert attached["model_key"] == "pinn"
            assert attached["requires_flow"] is False

            inf_vid = sess.dispatch("run_ml_inference", {"frame_idx": 2, "time_frac": 0.25, "n_steps": 1})
            assert inf_vid["model_key"] == "pinn"
            assert np.isfinite(inf_vid["mean_speed"])
            assert np.isfinite(inf_vid["max_speed"])
            assert inf_vid["rmse"] is not None and np.isfinite(inf_vid["rmse"])
            assert inf_vid["mae"] is not None and np.isfinite(inf_vid["mae"])
            assert os.path.isfile(inf_vid["plot_png"])
            assert sess.last_inference_field is not None

            # Export inferred field as .npz, .csv, .png
            npz_path = str(tmp_path / "inferred.npz")
            csv_path = str(tmp_path / "inferred.csv")
            png_path = str(tmp_path / "inferred.png")

            r_npz = sess.dispatch("export_inference_field", {"path": npz_path, "kind": "npz"})
            assert r_npz["kind"] == "npz" and os.path.isfile(npz_path)
            with np.load(npz_path) as data:
                assert {"u", "v", "mag"}.issubset(set(data.files))
                assert list(data["u"].shape) == inf_vid["grid_shape"]

            r_csv = sess.dispatch("export_inference_field", {"path": csv_path, "kind": "csv"})
            assert r_csv["kind"] == "csv" and os.path.isfile(csv_path)
            with open(csv_path, encoding="utf-8") as f:
                header = f.readline().strip()
                rows = [line for line in f if line.strip()]
            assert header == "x,y,u,v,speed"
            assert len(rows) == inf_vid["grid_shape"][0] * inf_vid["grid_shape"][1]

            r_png = sess.dispatch("export_inference_field", {"path": png_path, "kind": "png"})
            assert r_png["kind"] == "png" and os.path.isfile(png_path)
            assert os.path.getsize(png_path) > 1000
        finally:
            sess.close()

        # 2. Fresh session with NO video/flow: load_ml_model(.pt) and run standalone inference
        sess2 = SindySession(temp_dir=str(tmp_path / "infer_standalone_sess"))
        try:
            loaded = sess2.dispatch("load_ml_model", {"path": pt_path})
            assert loaded["model_key"] == "pinn"
            assert loaded["requires_flow"] is False

            inf_sa = sess2.dispatch("run_ml_inference", {"time_frac": 0.4})
            assert inf_sa["model_key"] == "pinn"
            assert inf_sa["rmse"] is None
            assert np.isfinite(inf_sa["mean_speed"])
            assert np.isfinite(inf_sa["max_speed"])
            assert os.path.isfile(inf_sa["plot_png"])

            sa_npz = str(tmp_path / "standalone.npz")
            sess2.dispatch("export_inference_field", {"path": sa_npz, "kind": "npz"})
            assert os.path.isfile(sa_npz)
        finally:
            sess2.close()

    def test_sindy_free_rollout_and_divergence_guard(self, sample_video, tmp_path):
        sess = SindySession(temp_dir=str(tmp_path / "rollout_sess"))
        try:
            sess.dispatch("open_video", {"path": sample_video})
            of = sess.dispatch("run_optical_flow", {"backend": "farneback"})
            sess.dispatch("run_sindy", {"degree": 2, "threshold": 0.05})

            # Normal free rollout from frame 1
            pr = sess.dispatch("run_prediction", {"free_rollout": True})
            assert pr["free_rollout"] is True
            assert isinstance(pr["diverged"], bool)
            assert np.isfinite(pr["overall"]["rmse"])
            assert np.isfinite(pr["overall"]["derivative_rmse"])
            assert pr["per_frame_rmse"][0] == pytest.approx(0.0, abs=1e-6)
            assert len(pr["per_frame_rmse"]) == of["frames"]
            assert sess.pred is not None and np.isfinite(sess.pred).all()

            # Force an exploding model to verify the 10*max(|V_flow|) divergence guard
            class _ExplodingModel:
                def predict(self, X):
                    return np.full((X.shape[0], 2), 1e9, dtype=np.float64)

            sess.sindy_model = _ExplodingModel()
            pr_div = sess.dispatch("run_prediction", {"free_rollout": True})
            assert pr_div["free_rollout"] is True
            assert pr_div["diverged"] is True
            assert sess.pred is not None and np.isfinite(sess.pred).all()
            assert np.isfinite(pr_div["overall"]["rmse"])
        finally:
            sess.close()
