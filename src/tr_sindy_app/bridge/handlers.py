"""Stateful session & JSON-RPC method handlers for the TR-SINDy bridge."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

from .. import (
    __version__,
    analysis,
    export,
    ml_models,
    optical_flow,
    project,
    quality,
    reliability,
    sindy_core,
)
from . import plots
from .. import videoprobe

DEFAULT_SETTINGS = {
    "mmap_dir": "",
    "default_backend": "farneback",
    "recent_count": 10,
    "ffmpeg_path": "",
    "auto_save": True,
}

def _deeponet_sensor_idx(h: int, w: int, n_sensors: int) -> np.ndarray:
    """Flat indices of ~n_sensors sensors on an even 2D lattice over an h x w grid."""
    n_sensors = max(1, min(int(n_sensors), h * w))
    ny = max(1, int(round(np.sqrt(n_sensors * h / max(w, 1)))))
    nx = max(1, int(np.ceil(n_sensors / ny)))
    ys = np.linspace(0, h - 1, min(ny, h)).round().astype(int)
    xs = np.linspace(0, w - 1, min(nx, w)).round().astype(int)
    idx = (ys[:, None] * w + xs[None, :]).ravel()
    return np.unique(idx)[:n_sensors]


ML_MODEL_SPECS: list[dict[str, Any]] = [
    {
        "key": "pinn",
        "name": "PINN (Navier-Stokes)",
        "requires_torch": True,
        "description": "Physics-Informed Neural Network fitted to the optical-flow field under the non-dimensional 2D incompressible Navier-Stokes equations (Re = U·L/ν from the calibrated field of view). ν in m²/s: air 1.5e-5, water 1.0e-6. Lambda pde sets how strongly the physics smooths the measured field.",
        "params": {
            "hidden": 64,
            "layers": 4,
            "nu": 1.5e-5,
            "lr": 0.002,
            "steps": 1500,
            "lambda_data": 1.0,
            "lambda_pde": 0.1,
            "n_samples": 16384,
        },
    },
    {
        "key": "ae_sindy",
        "name": "Autoencoder-SINDy",
        "requires_torch": True,
        "description": "Nonlinear autoencoder compressing flow snapshots into a latent SINDy dynamical system; the comparison is a free latent rollout from the first frame.",
        "params": {
            "latent_dim": 4,
            "hidden": 48,
            "epochs": 1500,
            "lr": 0.002,
            "threshold": 0.05,
            "poly_order": 2,
        },
    },
    {
        "key": "fno",
        "name": "FNO-2D (Fourier Neural Operator)",
        "requires_torch": True,
        "description": "2D spectral convolution operator learning next-step velocity fields.",
        "params": {
            "modes": 6,
            "width": 16,
            "n_layers": 2,
            "epochs": 60,
            "lr": 0.003,
            "batch_size": 4,
        },
    },
    {
        "key": "deeponet",
        "name": "DeepONet",
        "requires_torch": True,
        "description": "Branch-trunk operator network reconstructing the full velocity field from sparse (u, v) sensor readings.",
        "params": {
            "n_sensors": 64,
            "hidden": 64,
            "epochs": 30,
            "lr": 0.002,
            "batch_size": 4096,
        },
    },
    {
        "key": "convlstm",
        "name": "ConvLSTM Sequence",
        "requires_torch": True,
        "description": "Spatiotemporal convolutional LSTM forecasting the next velocity field (predicts the change from the current frame).",
        "params": {
            "hidden": 16,
            "kernel": 3,
            "epochs": 60,
            "lr": 0.003,
            "horizon": 1,
        },
    },
    {
        "key": "vae",
        "name": "Flow VAE",
        "requires_torch": True,
        "description": "Variational Autoencoder for generative flow-field reconstruction and sampling.",
        "params": {
            "latent_dim": 8,
            "hidden": 128,
            "beta": 1.0,
            "epochs": 400,
            "lr": 0.002,
            "batch_size": 8,
        },
    },
    {
        "key": "pod_ridge",
        "name": "POD-Ridge Surrogate",
        "requires_torch": False,
        "description": "Proper Orthogonal Decomposition (SVD) reduced-order model with Ridge regression forecasting the next velocity field in modal coordinates. Runs natively on CPU/Android with NumPy and scikit-learn.",
        "params": {
            "n_modes": 12,
            "alpha": 0.1,
            "lags": 2,
        },
    },
    {
        "key": "mlp_surrogate",
        "name": "MLP Neural Surrogate",
        "requires_torch": False,
        "description": "Lightweight scikit-learn multi-layer perceptron trained on POD-compressed flow modes to forecast future velocity fields on-device without PyTorch.",
        "params": {
            "n_modes": 12,
            "hidden": 64,
            "max_iter": 200,
            "alpha": 0.001,
        },
    },
    {
        "key": "rf_sensor",
        "name": "RF Sensor Reconstructor",
        "requires_torch": False,
        "description": "Random Forest surrogate reconstructing the full 2D velocity field from sparse (u, v) lattice sensors on held-out frames using scikit-learn.",
        "params": {
            "n_sensors": 32,
            "n_modes": 10,
            "n_estimators": 40,
            "max_depth": 12,
        },
    },
    {
        "key": "ensemble",
        "name": "Ensemble Uncertainty",
        "requires_torch": False,
        "description": "SINDy ensemble bagged over whole frames (block bootstrap). Reported σ combines the spread between members with a model-error term calibrated on other frames; the summary shows how often the true error falls within 2σ.",
        "params": {
            "n_models": 5,
            "threshold": 0.07,
        },
    },
    {
        "key": "gan",
        "name": "Flow GAN",
        "requires_torch": True,
        "description": "Generative Adversarial Network synthesizing realistic flow snapshots.",
        "params": {
            "noise_dim": 16,
            "hidden": 128,
            "epochs": 400,
            "lr": 0.0005,
            "batch_size": 8,
        },
    },
    {
        "key": "causal",
        "name": "Granger / Causal SINDy",
        "requires_torch": False,
        "description": "Pairwise Granger causality and causal coefficient summary between velocity components.",
        "params": {
            "max_lag": 4,
        },
    },
]


def _data_root() -> str:
    env_dir = os.environ.get("TR_DATA_DIR")
    if env_dir:
        os.makedirs(env_dir, exist_ok=True)
        return env_dir
    home_dir = os.path.join(os.path.expanduser("~"), ".tr_sindy")
    os.makedirs(home_dir, exist_ok=True)
    return home_dir


class SindySession:
    """Holds all runtime state for one TR-SINDy UI session."""

    def __init__(self, temp_dir: Optional[str] = None) -> None:
        if temp_dir:
            os.makedirs(temp_dir, exist_ok=True)
            self.temp_dir = temp_dir
            self._owns_temp = False
        else:
            env_dir = os.environ.get("TR_DATA_DIR")
            if env_dir:
                os.makedirs(env_dir, exist_ok=True)
                self.temp_dir = tempfile.mkdtemp(prefix="tr_sindy_sess_", dir=env_dir)
            else:
                self.temp_dir = tempfile.mkdtemp(prefix="tr_sindy_sess_")
            self._owns_temp = True

        self._emit: Optional[Callable[[dict[str, Any]], None]] = None
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._job_lock = threading.Lock()
        self._active_job: Optional[str] = None
        self._plot_seq = 0

        # Pipeline state
        self.video_file: Optional[str] = None
        self.video_info: dict[str, Any] = {}
        self.roi_box: Optional[list[int]] = None
        self.calib_px: float = 100.0
        self.calib_m: float = 0.1
        self.meters_per_pixel: float = 0.001

        self.flow_cfg: dict[str, Any] = {
            "backend": "farneback",
            "multiscale": False,
            "multiscale_levels": 3,
            "temporal_smoothing": "none",
            "temporal_alpha": 0.6,
            "temporal_window": 3,
            "enable_gauss": False,
            "gauss_ksize": 5,
            "gauss_sigma": 1.3,
            "enable_nlm": False,
            "compute_quality": True,
        }
        self.sindy_cfg: dict[str, Any] = {
            "method": "classical",
            "library": "polynomial",
            "degree": 3,
            "n_freq": 1,
            "optimizer": "stlsq",
            "threshold": 0.07,
            "divergence_free": False,
            "include_control": False,
            "batch_size": 100000,
        }

        self.mmap_paths: dict[str, str] = {}
        self.of_result: Optional[dict[str, Any]] = None
        self.sindy_result: Optional[dict[str, Any]] = None
        self.sindy_model: Any = None
        self.X_data: Optional[np.ndarray] = None
        self.Xdot_data: Optional[np.ndarray] = None
        self.feature_names: list[str] = []
        self.pred: Optional[np.ndarray] = None
        self.last_errors: Optional[dict[str, Any]] = None
        self.last_ml_model: Any = None
        self.last_ml_key: Optional[str] = None
        self.last_ml_grid_shape: Optional[list[int]] = None
        self.last_ml_train_stats: Optional[dict[str, Any]] = None
        self.last_reliability: Optional[dict[str, Any]] = None
        self.loaded_ml_model: Any = None
        self.loaded_ml_info: dict[str, Any] = {}
        self.last_inference_field: Optional[dict[str, Any]] = None
        self.history = project.ProcessingHistory()

        project.install_builtin_presets()

    def set_emitter(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._emit = fn

    def _send_event(self, event: dict[str, Any]) -> None:
        if self._emit is not None:
            self._emit(event)

    def _next_png(self, stem: str) -> str:
        self._plot_seq += 1
        return os.path.join(self.temp_dir, f"{stem}_{self._plot_seq:04d}.png")

    def close(self) -> None:
        self._cancel_event.set()
        if self._owns_temp and os.path.isdir(self.temp_dir):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    #  Dispatcher
    # ------------------------------------------------------------------
    def dispatch(self, method: str, params: dict[str, Any]) -> Any:
        fn = getattr(self, f"rpc_{method}", None)
        if fn is None:
            raise ValueError(f"Unknown method: {method!r}")
        return fn(params)

    def _run_job(
        self,
        job_name: str,
        fn: Callable[[], dict[str, Any]],
        as_async: bool,
    ) -> dict[str, Any]:
        if not as_async:
            self._cancel_event.clear()
            return fn()

        with self._job_lock:
            if self._active_job is not None:
                raise RuntimeError(f"Another job ({self._active_job}) is already running.")
            prev_thread = self._worker_thread
            self._cancel_event.clear()
            self._active_job = job_name

        if prev_thread is not None and prev_thread.is_alive():
            prev_thread.join(timeout=1.0)

        def _target() -> None:
            event_payload: dict[str, Any]
            try:
                res = fn()
                event_payload = {"event": "done", "job": job_name, "result": res}
            except Exception as exc:
                event_payload = {
                    "event": "error",
                    "job": job_name,
                    "error": {"message": str(exc), "type": type(exc).__name__},
                }
            finally:
                with self._job_lock:
                    if self._active_job == job_name:
                        self._active_job = None
            self._send_event(event_payload)

        with self._job_lock:
            self._worker_thread = threading.Thread(target=_target, daemon=True)
            self._worker_thread.start()
        return {"job": job_name, "started": True}

    # ------------------------------------------------------------------
    #  System / Settings / Session
    # ------------------------------------------------------------------
    def rpc_ping(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "backends": optical_flow.available_backends(),
            "pysindy_available": sindy_core.has_pysindy(),
            "torch_available": ml_models.torch_available(),
            "gpu_available": ml_models.gpu_available(),
            "temp_dir": self.temp_dir,
            "presets": self._usable_presets(),
            "recent": project.load_recent(),
        }

    def rpc_cancel_job(self, params: dict[str, Any]) -> dict[str, Any]:
        self._cancel_event.set()
        with self._job_lock:
            active = self._active_job
        return {"cancelled": True, "active_job": active}

    def _settings_path(self) -> str:
        return os.path.join(_data_root(), "settings.json")

    def rpc_get_settings(self, params: dict[str, Any]) -> dict[str, Any]:
        out = dict(DEFAULT_SETTINGS)
        out["mmap_dir"] = os.path.join(_data_root(), "velocity_mmaps")
        p = self._settings_path()
        if os.path.exists(p):
            try:
                with open(p) as f:
                    out.update(json.load(f))
            except Exception:
                pass
        return out

    def rpc_save_settings(self, params: dict[str, Any]) -> dict[str, Any]:
        cur = self.rpc_get_settings({})
        for k in DEFAULT_SETTINGS:
            if k in params:
                cur[k] = params[k]
        with open(self._settings_path(), "w") as f:
            json.dump(cur, f, indent=2)
        return cur

    def rpc_get_session_state(self, params: dict[str, Any]) -> dict[str, Any]:
        return {
            "video_file": self.video_file,
            "video_info": self.video_info,
            "roi_box": self.roi_box,
            "calib_px": self.calib_px,
            "calib_m": self.calib_m,
            "meters_per_pixel": self.meters_per_pixel,
            "flow_cfg": self.flow_cfg,
            "sindy_cfg": self.sindy_cfg,
            "has_flow": self.of_result is not None,
            "has_sindy": self.sindy_model is not None,
            "has_prediction": self.pred is not None,
            "n_frames": int(self.of_result["frames"]) if self.of_result else 0,
            "history": self.history.to_list(),
        }

    # ------------------------------------------------------------------
    #  Video / ROI / Calibration
    # ------------------------------------------------------------------
    def rpc_open_video(self, params: dict[str, Any]) -> dict[str, Any]:
        path = str(params.get("path", "")).strip()
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Video file not found: {path!r}")
        cap = videoprobe.open_capture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        vp = videoprobe.probe(path, cap)
        fps = float(vp["fps"])
        frame_count = int(vp["frame_count"])
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise RuntimeError("Could not read first frame from video.")
        # Use decoded frame dimensions (handles portrait rotation metadata on phone videos).
        height, width = int(frame.shape[0]), int(frame.shape[1])

        png_path = self._next_png("video_first_frame")
        cv2.imwrite(png_path, frame)

        self.video_file = path
        self.roi_box = [0, 0, width, height]
        # Reset downstream pipeline artifacts from any previously opened video
        self.of_result = None
        self.sindy_result = None
        self.sindy_model = None
        self.X_data = None
        self.Xdot_data = None
        self.pred = None
        self.last_errors = None
        self.last_reliability = None
        self.video_info = {
            "path": path,
            "filename": os.path.basename(path),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "fps_guessed": bool(vp["fps_guessed"]),
            "first_frame_png": png_path,
            "default_roi": [0, 0, width, height],
        }
        self.history.log("open_video", {"path": path}, notes=f"{width}x{height} @ {fps:.1f} fps")
        project.save_recent(path)
        out = dict(self.video_info)
        out["recent"] = project.load_recent()
        return out

    def rpc_set_roi_calibration(self, params: dict[str, Any]) -> dict[str, Any]:
        roi = params.get("roi_box")
        if roi is not None:
            if len(roi) != 4:
                raise ValueError("roi_box must have 4 integers [x1, y1, x2, y2]")
            x1, y1, x2, y2 = (int(v) for v in roi)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Invalid ROI box: {roi}")
            self.roi_box = [x1, y1, x2, y2]
        if "calib_px" in params:
            self.calib_px = max(float(params["calib_px"]), 1e-6)
        if "calib_m" in params:
            self.calib_m = max(float(params["calib_m"]), 1e-9)
        self.meters_per_pixel = self.calib_m / self.calib_px

        preview_png = ""
        if self.video_file and self.roi_box:
            cap = videoprobe.open_capture(self.video_file)
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                x1, y1, x2, y2 = self.roi_box
                h, w = frame.shape[:2]
                x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
                y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
                self.roi_box = [x1, y1, x2, y2]
                crop = frame[y1:y2, x1:x2]
                preview_png = self._next_png("roi_preview")
                cv2.imwrite(preview_png, crop)

        self.history.log(
            "roi_calibration",
            {"roi_box": self.roi_box, "meters_per_pixel": self.meters_per_pixel},
        )
        return {
            "roi_box": self.roi_box,
            "calib_px": self.calib_px,
            "calib_m": self.calib_m,
            "meters_per_pixel": self.meters_per_pixel,
            "preview_png": preview_png,
        }

    # ------------------------------------------------------------------
    #  Helper: open memmaps
    # ------------------------------------------------------------------
    def _open_mmaps(self) -> tuple[np.memmap, np.memmap, np.memmap]:
        if not self.of_result or not self.mmap_paths:
            raise RuntimeError("Run optical flow first.")
        n = int(self.of_result["frames"])
        h = int(self.of_result["roi_h"])
        w = int(self.of_result["roi_w"])
        u = np.memmap(self.mmap_paths["u"], dtype=np.float32, mode="r", shape=(n, h, w))
        v = np.memmap(self.mmap_paths["v"], dtype=np.float32, mode="r", shape=(n, h, w))
        fr = np.memmap(self.mmap_paths["frames"], dtype=np.uint8, mode="r", shape=(n, h, w))
        return u, v, fr

    # ------------------------------------------------------------------
    #  Step 1: Optical Flow
    # ------------------------------------------------------------------
    def rpc_run_optical_flow(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self.video_file:
            raise RuntimeError("No video loaded. Open a video first.")
        as_async = bool(params.get("async", False))
        cfg_in = params.get("config", params)
        for k in list(self.flow_cfg.keys()):
            if k in cfg_in:
                self.flow_cfg[k] = cfg_in[k]

        def _work() -> dict[str, Any]:
            cfg = optical_flow.FlowConfig(
                backend=str(self.flow_cfg.get("backend", "farneback")),
                multiscale=bool(self.flow_cfg.get("multiscale", False)),
                multiscale_levels=int(self.flow_cfg.get("multiscale_levels", 3)),
                temporal_smoothing=str(self.flow_cfg.get("temporal_smoothing", "none")),
                temporal_alpha=float(self.flow_cfg.get("temporal_alpha", 0.6)),
                temporal_window=int(self.flow_cfg.get("temporal_window", 3)),
                enable_gauss=bool(self.flow_cfg.get("enable_gauss", False)),
                gauss_ksize=int(self.flow_cfg.get("gauss_ksize", 5)) | 1,
                gauss_sigma=float(self.flow_cfg.get("gauss_sigma", 1.3)),
                enable_nlm=bool(self.flow_cfg.get("enable_nlm", False)),
                compute_quality=bool(self.flow_cfg.get("compute_quality", True)),
            )
            mmap_dir = os.path.join(self.temp_dir, "mmaps")
            os.makedirs(mmap_dir, exist_ok=True)
            self.mmap_paths = {
                "u": os.path.join(mmap_dir, "u.dat"),
                "v": os.path.join(mmap_dir, "v.dat"),
                "frames": os.path.join(mmap_dir, "frames.dat"),
            }
            roi = self.roi_box or self.video_info.get("default_roi")
            last_preview = {"path": ""}

            def _prog(cur: int, tot: int, stage: str) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("Optical flow cancelled.")
                self._send_event(
                    {
                        "event": "progress",
                        "job": "optical_flow",
                        "current": cur,
                        "total": tot,
                        "fraction": cur / max(tot, 1),
                        "stage": stage,
                    }
                )

            def _prev(bgr: np.ndarray, idx: int) -> None:
                p = self._next_png("of_preview")
                cv2.imwrite(p, bgr)
                last_preview["path"] = p
                self._send_event(
                    {"event": "preview", "job": "optical_flow", "frame": idx, "png": p}
                )

            res = optical_flow.process_video(
                self.video_file,
                roi,
                self.meters_per_pixel,
                cfg,
                self.mmap_paths,
                progress_cb=_prog,
                preview_cb=_prev,
                known_total=self.video_info.get("frame_count"),
                known_fps=self.video_info.get("fps"),
            )
            self.of_result = res
            # Reset downstream
            self.sindy_result = None
            self.sindy_model = None
            self.X_data = None
            self.Xdot_data = None
            self.pred = None
            self.last_errors = None
            self.last_reliability = None

            # Compute per-frame mean & max speed in O(H*W) memory (avoid full-stack copy)
            u, v, _ = self._open_mmaps()
            mean_speeds: list[float] = []
            max_speed = 0.0
            for i in range(res["frames"]):
                spd = np.hypot(u[i], v[i])
                mean_speeds.append(float(np.mean(spd)))
                fmax = float(np.max(spd))
                if fmax > max_speed:
                    max_speed = fmax
            mean_speed = float(np.mean(mean_speeds)) if mean_speeds else 0.0

            qlog = res.get("quality_log", [])
            q_summary = {}
            if qlog:
                q_summary = {
                    "fb_mean": float(np.mean([q["fb_mean"] for q in qlog])),
                    "valid_fraction": float(np.mean([q["valid_fraction"] for q in qlog])),
                }

            self.history.log(
                "optical_flow",
                self.flow_cfg,
                notes=f"{res['frames']} frames ({cfg.backend})",
            )
            return {
                "frames": int(res["frames"]),
                "roi_h": int(res["roi_h"]),
                "roi_w": int(res["roi_w"]),
                "fps": float(res["FPS"]),
                "backend": cfg.backend,
                "mean_speed": mean_speed,
                "max_speed": max_speed,
                "speed_series": mean_speeds,
                "quality": q_summary,
                "preview_png": last_preview["path"],
            }

        return self._run_job("optical_flow", _work, as_async)

    # ------------------------------------------------------------------
    #  Step 2: SINDy Fit, Equations, Cross-Validation, Model Comparison
    # ------------------------------------------------------------------
    def _make_sindy_cfg(self, cfg_in: dict[str, Any]) -> sindy_core.SINDyConfig:
        for k in list(self.sindy_cfg.keys()):
            if k in cfg_in:
                self.sindy_cfg[k] = cfg_in[k]
        batch_size = int(self.sindy_cfg.get("batch_size", 100000))
        if os.environ.get("TR_ANDROID") == "1":
            batch_size = min(batch_size, 25000)
        return sindy_core.SINDyConfig(
            method=str(self.sindy_cfg.get("method", "classical")),
            library=str(self.sindy_cfg.get("library", "polynomial")),
            degree=int(self.sindy_cfg.get("degree", 3)),
            n_freq=int(self.sindy_cfg.get("n_freq", 1)),
            optimizer=str(self.sindy_cfg.get("optimizer", "stlsq")),
            threshold=float(self.sindy_cfg.get("threshold", 0.07)),
            divergence_free=bool(self.sindy_cfg.get("divergence_free", False)),
            include_control=bool(self.sindy_cfg.get("include_control", False)),
            batch_size=batch_size,
        )

    @staticmethod
    def _frame_features(
        u_mm: np.memmap,
        v_mm: np.memmap,
        f: int,
        dt: float,
        dx: float = 1.0,
        dy: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute (X_frame, Xdot_frame) for a single frame using a 3-frame window.

        Matches ``sindy_core.build_sindy_dataset`` finite differences exactly
        (with physical spatial spacing ``dx``, ``dy`` in m/px) while using
        O(H * W) memory instead of O(N * H * W).
        """
        if dy is None:
            dy = dx
        dx_f = np.float32(dx)
        dy_f = np.float32(dy)
        n = u_mm.shape[0]
        uf = np.asarray(u_mm[f], dtype=np.float32)
        vf = np.asarray(v_mm[f], dtype=np.float32)

        def _grad_x(a: np.ndarray) -> np.ndarray:
            g = np.zeros_like(a)
            if a.shape[1] >= 2:
                if a.shape[1] > 2:
                    g[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / (np.float32(2.0) * dx_f)
                g[:, 0] = (a[:, 1] - a[:, 0]) / dx_f
                g[:, -1] = (a[:, -1] - a[:, -2]) / dx_f
            return g

        def _grad_y(a: np.ndarray) -> np.ndarray:
            g = np.zeros_like(a)
            if a.shape[0] >= 2:
                if a.shape[0] > 2:
                    g[1:-1, :] = (a[2:, :] - a[:-2, :]) / (np.float32(2.0) * dy_f)
                g[0, :] = (a[1, :] - a[0, :]) / dy_f
                g[-1, :] = (a[-1, :] - a[-2, :]) / dy_f
            return g

        u_x = _grad_x(uf)
        u_y = _grad_y(uf)
        v_x = _grad_x(vf)
        v_y = _grad_y(vf)
        u_xy = _grad_x(u_y)
        v_xy = _grad_x(v_y)

        if n <= 1:
            u_t = np.zeros_like(uf)
            v_t = np.zeros_like(vf)
        elif f == 0:
            u_t = (np.asarray(u_mm[1], dtype=np.float32) - uf) / dt
            v_t = (np.asarray(v_mm[1], dtype=np.float32) - vf) / dt
        elif f == n - 1:
            u_t = (uf - np.asarray(u_mm[n - 2], dtype=np.float32)) / dt
            v_t = (vf - np.asarray(v_mm[n - 2], dtype=np.float32)) / dt
        else:
            u_t = (
                np.asarray(u_mm[f + 1], dtype=np.float32)
                - np.asarray(u_mm[f - 1], dtype=np.float32)
            ) / (2.0 * dt)
            v_t = (
                np.asarray(v_mm[f + 1], dtype=np.float32)
                - np.asarray(v_mm[f - 1], dtype=np.float32)
            ) / (2.0 * dt)

        X_f = np.stack([uf, vf, u_x, u_y, v_x, v_y, u_xy, v_xy], axis=-1).reshape(-1, 8)
        Xdot_f = np.stack([u_t, v_t], axis=-1).reshape(-1, 2)
        return X_f, Xdot_f

    def _ensure_sindy_dataset(
        self,
        max_samples: Optional[int] = None,
        progress_job: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, list[str], float]:
        u, v, _ = self._open_mmaps()
        dt = 1.0 / float(self.of_result.get("FPS", 30.0))
        dx = float(self.of_result.get("meters_per_pixel", self.meters_per_pixel))
        names = ["u", "v", "u_x", "u_y", "v_x", "v_y", "u_xy", "v_xy"]
        if self.X_data is not None and self.Xdot_data is not None:
            return self.X_data, self.Xdot_data, self.feature_names or names, dt

        n, h, w = u.shape
        total_rows = n * h * w
        limit = max_samples or int(self.sindy_cfg.get("batch_size", 100000))
        rng = np.random.default_rng(0)

        if total_rows <= limit:
            X = np.empty((total_rows, 8), dtype=np.float32)
            Xdot = np.empty((total_rows, 2), dtype=np.float32)
            idx = 0
            nrow = h * w
            for f in range(n):
                if self._cancel_event.is_set():
                    raise RuntimeError("SINDy cancelled.")
                Xf, Xdf = self._frame_features(u, v, f, dt, dx=dx, dy=dx)
                X[idx : idx + nrow] = Xf
                Xdot[idx : idx + nrow] = Xdf
                idx += nrow
                if progress_job:
                    self._send_event(
                        {
                            "event": "progress",
                            "job": progress_job,
                            "current": f + 1,
                            "total": n,
                            "fraction": 0.65 * (f + 1) / max(n, 1),
                            "stage": "building derivatives",
                        }
                    )
        else:
            per_frame = max(1, limit // max(n, 1))
            xs, xds = [], []
            nrow = h * w
            # One pixel sample shared by every frame, so rows stay aligned in
            # time (frame-major, same pixel order): Weak SINDy's temporal test
            # functions need each pixel's history.
            sel = rng.choice(nrow, size=per_frame, replace=False) if nrow > per_frame else None
            for f in range(n):
                if self._cancel_event.is_set():
                    raise RuntimeError("SINDy cancelled.")
                Xf, Xdf = self._frame_features(u, v, f, dt, dx=dx, dy=dx)
                if sel is not None:
                    xs.append(Xf[sel])
                    xds.append(Xdf[sel])
                else:
                    xs.append(Xf)
                    xds.append(Xdf)
                if progress_job:
                    self._send_event(
                        {
                            "event": "progress",
                            "job": progress_job,
                            "current": f + 1,
                            "total": n,
                            "fraction": 0.65 * (f + 1) / max(n, 1),
                            "stage": "sampling derivatives",
                        }
                    )
            X = np.concatenate(xs, axis=0)
            Xdot = np.concatenate(xds, axis=0)

        self.X_data = X
        self.Xdot_data = Xdot
        self.feature_names = names
        self.sindy_rows_per_frame = int(X.shape[0] // max(n, 1))
        return self.X_data, self.Xdot_data, self.feature_names, dt

    def rpc_run_sindy(self, params: dict[str, Any]) -> dict[str, Any]:
        as_async = bool(params.get("async", False))
        cfg = self._make_sindy_cfg(params.get("config", params))

        def _work() -> dict[str, Any]:
            # Rebuild bounded dataset fresh in case optical flow changed
            self.X_data = None
            u, _, _ = self._open_mmaps()
            total_pixels = int(u.shape[0] * u.shape[1] * u.shape[2])
            X, Xdot, names, dt = self._ensure_sindy_dataset(
                max_samples=cfg.batch_size, progress_job="sindy"
            )

            def _prog(cur: int, tot: int, stage: str) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("SINDy cancelled.")
                frac = 0.70 if cur == 0 else 1.0
                self._send_event(
                    {
                        "event": "progress",
                        "job": "sindy",
                        "current": cur,
                        "total": tot,
                        "fraction": frac,
                        "stage": "fitting sparse model",
                    }
                )

            res = sindy_core.fit_sindy(
                X, Xdot, dt, cfg, feature_names=names, progress_cb=_prog,
                rows_per_frame=getattr(self, "sindy_rows_per_frame", None),
            )
            model = res["model"]
            eqs = [str(e) for e in model.equations()]
            try:
                coefs = np.asarray(model.coefficients())
                n_terms = int(np.count_nonzero(np.abs(coefs) > 1e-12))
            except Exception:
                coefs = None
                n_terms = 0
            res["equations"] = eqs
            res["coefficients"] = coefs
            self.sindy_result = res
            self.sindy_model = model
            self.pred = None
            self.last_reliability = None

            self.history.log("sindy_fit", self.sindy_cfg, notes=f"{n_terms} active terms")
            return {
                "equations": eqs,
                "n_terms": n_terms,
                "method": cfg.method,
                "library": cfg.library,
                "optimizer": cfg.optimizer,
                "threshold": cfg.threshold,
                "subsample_size": int(res.get("n_samples_fit", len(X))),
                "total_samples": total_pixels,
                "feature_names": names,
            }

        return self._run_job("sindy", _work, as_async)

    def rpc_get_equations(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self.sindy_result:
            return {"equations": [], "n_terms": 0}
        coefs = self.sindy_result.get("coefficients")
        n_terms = int(np.count_nonzero(np.abs(coefs) > 1e-12)) if coefs is not None else 0
        return {
            "equations": self.sindy_result.get("equations", []),
            "n_terms": n_terms,
            "method": self.sindy_cfg.get("method", "classical"),
            "library": self.sindy_cfg.get("library", "polynomial"),
        }

    def rpc_run_cross_validation(self, params: dict[str, Any]) -> dict[str, Any]:
        as_async = bool(params.get("async", False))
        k = int(params.get("k", 5))
        cfg = self._make_sindy_cfg(params.get("config", params))

        def _work() -> dict[str, Any]:
            X, Xdot, _, dt = self._ensure_sindy_dataset(progress_job="cross_validation")

            def _cv_prog(cur: int, tot: int, _stage: str) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("Cross-validation cancelled.")
                self._send_event(
                    {
                        "event": "progress",
                        "job": "cross_validation",
                        "current": cur,
                        "total": tot,
                        "fraction": cur / max(tot, 1),
                        "stage": "cross-validation",
                    }
                )

            res = sindy_core.kfold_cross_validate(X, Xdot, dt, cfg, k=k, progress_cb=_cv_prog)
            stab = res.get("stability") or {}
            self.history.log(
                "cross_validate", {"k": k}, notes=f"mean RMSE {res['rmse_mean']:.4g}"
            )
            return {
                "k": k,
                "fold_rmses": [float(x) for x in res["rmse_per_fold"]],
                "mean_rmse": float(res["rmse_mean"]),
                "std_rmse": float(res["rmse_std"]),
                "coef_std": float(stab.get("coef_std_mean", 0.0)),
            }

        return self._run_job("cross_validation", _work, as_async)

    def rpc_run_model_comparison(self, params: dict[str, Any]) -> dict[str, Any]:
        as_async = bool(params.get("async", False))

        def _work() -> dict[str, Any]:
            X, Xdot, _, dt = self._ensure_sindy_dataset(progress_job="model_comparison")
            labeled = [
                ("Poly deg 2 (STLSQ)", sindy_core.SINDyConfig(library="polynomial", degree=2, threshold=0.07)),
                ("Poly deg 3 (STLSQ)", sindy_core.SINDyConfig(library="polynomial", degree=3, threshold=0.07)),
                ("Fourier (STLSQ)", sindy_core.SINDyConfig(library="fourier", n_freq=1, threshold=0.07)),
                ("Poly deg 2 (SR3)", sindy_core.SINDyConfig(library="polynomial", degree=2, optimizer="sr3", threshold=0.07)),
            ]

            def _cmp_prog(cur: int, tot: int, _stage: str) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("Model comparison cancelled.")
                self._send_event(
                    {
                        "event": "progress",
                        "job": "model_comparison",
                        "current": cur,
                        "total": tot,
                        "fraction": cur / max(tot, 1),
                        "stage": "comparing models",
                    }
                )

            rows = sindy_core.compare_models(
                X, Xdot, dt, [c for _, c in labeled], progress_cb=_cmp_prog
            )
            clean = []
            for (label, _), r in zip(labeled, rows):
                rmse = float(r.get("rmse", 0.0))
                clean.append(
                    {
                        "name": label,
                        "rmse": rmse if np.isfinite(rmse) else None,
                        "n_terms": int(r.get("n_terms", 0)),
                        "library": str(r.get("library", "")),
                        "optimizer": str(r.get("optimizer", "")),
                        "error": r.get("error"),
                    }
                )
            self.history.log("compare_models", {}, notes=f"{len(clean)} models compared")
            return {"models": clean}

        return self._run_job("model_comparison", _work, as_async)

    def rpc_run_pareto_sweep(self, params: dict[str, Any]) -> dict[str, Any]:
        as_async = bool(params.get("async", False))
        base_cfg = self._make_sindy_cfg(params.get("config", params))
        raw_thresholds = params.get("thresholds")
        if raw_thresholds:
            thresholds = [float(x) for x in raw_thresholds if float(x) > 0.0]
        else:
            thresholds = [0.005, 0.01, 0.02, 0.04, 0.07, 0.12, 0.20, 0.35]
        if not thresholds:
            thresholds = [0.005, 0.01, 0.02, 0.04, 0.07, 0.12, 0.20, 0.35]

        def _work() -> dict[str, Any]:
            X, Xdot, names, dt = self._ensure_sindy_dataset(
                max_samples=base_cfg.batch_size, progress_job="pareto_sweep"
            )
            max_eval = min(len(X), 25000)
            X_eval = X[:max_eval]
            Xdot_eval = Xdot[:max_eval].astype(np.float64)
            n_pts = int(Xdot_eval.size)

            points: list[dict[str, Any]] = []
            tot = len(thresholds)
            for idx, lam in enumerate(thresholds):
                if self._cancel_event.is_set():
                    raise RuntimeError("Pareto sweep cancelled.")
                cfg_i = sindy_core.SINDyConfig(
                    method=base_cfg.method,
                    library=base_cfg.library,
                    degree=base_cfg.degree,
                    n_freq=base_cfg.n_freq,
                    optimizer=base_cfg.optimizer,
                    threshold=float(lam),
                    divergence_free=base_cfg.divergence_free,
                    include_control=base_cfg.include_control,
                    batch_size=base_cfg.batch_size,
                )
                try:
                    fit = sindy_core.fit_sindy(
                        X, Xdot, dt, cfg_i, feature_names=names,
                        rows_per_frame=getattr(self, "sindy_rows_per_frame", None),
                    )
                    model = fit["model"]
                    coefs = np.asarray(model.coefficients())
                    n_terms = int(np.count_nonzero(np.abs(coefs) > 1e-12))
                    pred_dot = sindy_core.predict_sindy(model, X_eval, flip=False).astype(np.float64)
                    diff = pred_dot - Xdot_eval
                    mse = float(np.mean(diff**2))
                    rmse = float(np.sqrt(mse))
                    aic = float(n_pts * np.log(mse + 1e-18) + 2.0 * n_terms)
                    points.append(
                        {
                            "threshold": float(lam),
                            "n_terms": n_terms,
                            "rmse": rmse,
                            "aic": aic,
                        }
                    )
                except Exception as exc:
                    points.append(
                        {
                            "threshold": float(lam),
                            "n_terms": 0,
                            "rmse": None,
                            "aic": None,
                            "error": str(exc),
                        }
                    )

                self._send_event(
                    {
                        "event": "progress",
                        "job": "pareto_sweep",
                        "current": idx + 1,
                        "total": tot,
                        "fraction": 0.65 + 0.35 * (idx + 1) / max(tot, 1),
                        "stage": f"sweeping λ={lam:g}",
                    }
                )

            valid_nonzero = [
                p
                for p in points
                if p["n_terms"] > 0 and p["aic"] is not None and np.isfinite(p["aic"])
            ]
            if valid_nonzero:
                best = min(valid_nonzero, key=lambda p: p["aic"])
                rec_threshold = float(best["threshold"])
            else:
                valid_any = [
                    p for p in points if p["rmse"] is not None and np.isfinite(p["rmse"])
                ]
                rec_threshold = (
                    float(min(valid_any, key=lambda p: p["rmse"])["threshold"])
                    if valid_any
                    else float(thresholds[0])
                )

            self.history.log(
                "pareto_sweep",
                {"thresholds": thresholds},
                notes=f"recommended λ={rec_threshold:g}",
            )
            return {
                "points": points,
                "recommended_threshold": rec_threshold,
            }

        return self._run_job("pareto_sweep", _work, as_async)

    # ------------------------------------------------------------------
    #  Step 3: SINDy Prediction
    # ------------------------------------------------------------------
    def rpc_run_prediction(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.sindy_model is None:
            raise RuntimeError("Fit a SINDy model first.")
        as_async = bool(params.get("async", False))
        flip = bool(params.get("flip", False))
        free_rollout = bool(params.get("free_rollout", False))

        def _work() -> dict[str, Any]:
            u, v, _ = self._open_mmaps()
            dt = 1.0 / float(self.of_result.get("FPS", 30.0))
            dx = float(self.of_result.get("meters_per_pixel", self.meters_per_pixel))
            n, h, w = u.shape
            batch_size = int(self.sindy_cfg.get("batch_size", 100000))
            if os.environ.get("TR_ANDROID") == "1":
                batch_size = min(batch_size, 25000)
            div_free = bool(self.sindy_cfg.get("divergence_free", False))

            # SINDy predicts time derivatives a = (du/dt, dv/dt) in m/s^2.
            # In 1-step mode (free_rollout=False), reconstruct velocity at frame f
            # from ground-truth V[f-1] via 2nd-order trapezoidal integration.
            # In free-rollout mode (free_rollout=True), integrate purely from
            # V_pred[0] = V[0] using spatial derivatives of V_pred[f-1], with
            # safe clipping at 10 * max(|V_flow|) to guard unstable models.
            # Disk-backed like the flow fields, so a phone can page it out
            # (572 MB for a 520x720 ROI over 190 frames).  A fresh name per
            # run: an earlier map may still be open (locked on Windows).
            self._plot_seq += 1
            pred_path = os.path.join(self.temp_dir, "mmaps", f"pred_{self._plot_seq:04d}.dat")
            os.makedirs(os.path.dirname(pred_path), exist_ok=True)
            old_pred = getattr(self, "_pred_path", "")
            self.pred = None
            if old_pred:
                optical_flow._safe_remove(old_pred)
            self._pred_path = pred_path
            pred_arr = np.memmap(pred_path, dtype=np.float32, mode="w+", shape=(n, h, w, 2))
            prev_a: Optional[np.ndarray] = None
            deriv_sq_sum = 0.0
            deriv_count = 0
            diverged = False

            clip_bound = 1e6
            if free_rollout:
                v_scale = 0.0
                for fi in range(n):
                    fm = max(float(np.max(np.abs(u[fi]))), float(np.max(np.abs(v[fi]))))
                    if fm > v_scale:
                        v_scale = fm
                clip_bound = max(10.0 * v_scale, 1e-3)

            def _sanitize_and_clip(arr: np.ndarray) -> tuple[np.ndarray, bool]:
                non_finite = not np.isfinite(arr).all()
                clean = np.nan_to_num(arr, nan=0.0, posinf=clip_bound, neginf=-clip_bound)
                exceeded = bool(np.max(np.abs(clean)) > clip_bound) if clean.size else False
                if non_finite or exceeded:
                    clean = np.clip(clean, -clip_bound, clip_bound)
                    return clean.astype(np.float32, copy=False), True
                return clean.astype(np.float32, copy=False), False

            for f in range(n):
                if self._cancel_event.is_set():
                    raise RuntimeError("Prediction cancelled.")

                def _batch_prog(b_cur: int, b_tot: int, _stage: str, _f: int = f) -> None:
                    if self._cancel_event.is_set():
                        raise RuntimeError("Prediction cancelled.")
                    if b_tot > 1:
                        self._send_event(
                            {
                                "event": "progress",
                                "job": "prediction",
                                "current": _f + 1,
                                "total": n,
                                "fraction": (_f + b_cur / max(b_tot, 1)) / max(n, 1),
                                "stage": f"predicting frame {_f + 1}/{n}",
                            }
                        )

                if not free_rollout:
                    Xf, Xdf = self._frame_features(u, v, f, dt, dx=dx, dy=dx)
                    a_flat = sindy_core.predict_sindy(
                        self.sindy_model,
                        Xf,
                        batch_size=batch_size,
                        flip=flip,
                        progress_cb=_batch_prog,
                    )
                    diff_a = a_flat.astype(np.float64) - Xdf.astype(np.float64)
                    deriv_sq_sum += float(np.sum(diff_a * diff_a))
                    deriv_count += int(diff_a.shape[0])

                    a_curr = a_flat.reshape(h, w, 2)
                    if f == 0 or prev_a is None:
                        pu = np.asarray(u[0], dtype=np.float32)
                        pv = np.asarray(v[0], dtype=np.float32)
                    else:
                        pu, pv = sindy_core.integrate_velocity_step(
                            u[f - 1], v[f - 1], prev_a, a_curr, dt
                        )
                    if div_free:
                        pu, pv = sindy_core.project_divergence_free(pu, pv)
                    pred_arr[f, ..., 0] = pu
                    pred_arr[f, ..., 1] = pv
                    prev_a = a_curr
                else:
                    _, Xdf = self._frame_features(u, v, f, dt, dx=dx, dy=dx)
                    if f == 0 or prev_a is None:
                        pu = np.asarray(u[0], dtype=np.float32)
                        pv = np.asarray(v[0], dtype=np.float32)
                        if div_free:
                            pu, pv = sindy_core.project_divergence_free(pu, pv)
                        pred_arr[0, ..., 0] = pu
                        pred_arr[0, ..., 1] = pv
                        X_pred = sindy_core.frame_spatial_features(pu, pv, dx=dx, dy=dx)
                        a_flat = sindy_core.predict_sindy(
                            self.sindy_model,
                            X_pred,
                            batch_size=batch_size,
                            flip=flip,
                            progress_cb=_batch_prog,
                        )
                        if not np.isfinite(a_flat).all():
                            diverged = True
                            a_flat = np.nan_to_num(
                                a_flat,
                                nan=0.0,
                                posinf=clip_bound / max(dt, 1e-6),
                                neginf=-clip_bound / max(dt, 1e-6),
                            )
                        diff_a = a_flat.astype(np.float64) - Xdf.astype(np.float64)
                        deriv_sq_sum += float(np.sum(diff_a * diff_a))
                        deriv_count += int(diff_a.shape[0])
                        prev_a = a_flat.reshape(h, w, 2)
                    else:
                        pu_prev = pred_arr[f - 1, ..., 0]
                        pv_prev = pred_arr[f - 1, ..., 1]
                        # Heun / explicit trapezoidal free-rollout step purely from V_pred[f-1]
                        u_euler = pu_prev + np.float32(dt) * prev_a[..., 0]
                        v_euler = pv_prev + np.float32(dt) * prev_a[..., 1]
                        u_euler, c1 = _sanitize_and_clip(u_euler)
                        v_euler, c2 = _sanitize_and_clip(v_euler)
                        if c1 or c2:
                            diverged = True
                        X_euler = sindy_core.frame_spatial_features(u_euler, v_euler, dx=dx, dy=dx)
                        a_euler_flat = sindy_core.predict_sindy(
                            self.sindy_model,
                            X_euler,
                            batch_size=batch_size,
                            flip=flip,
                            progress_cb=_batch_prog,
                        )
                        if not np.isfinite(a_euler_flat).all():
                            diverged = True
                            a_euler_flat = np.nan_to_num(
                                a_euler_flat,
                                nan=0.0,
                                posinf=clip_bound / max(dt, 1e-6),
                                neginf=-clip_bound / max(dt, 1e-6),
                            )
                        a_euler = a_euler_flat.reshape(h, w, 2)
                        pu, pv = sindy_core.integrate_velocity_step(
                            pu_prev, pv_prev, prev_a, a_euler, dt
                        )
                        pu, c3 = _sanitize_and_clip(pu)
                        pv, c4 = _sanitize_and_clip(pv)
                        if c3 or c4:
                            diverged = True
                        if div_free:
                            pu, pv = sindy_core.project_divergence_free(pu, pv)
                        pred_arr[f, ..., 0] = pu
                        pred_arr[f, ..., 1] = pv

                        X_pred = sindy_core.frame_spatial_features(pu, pv, dx=dx, dy=dx)
                        a_next_flat = sindy_core.predict_sindy(
                            self.sindy_model,
                            X_pred,
                            batch_size=batch_size,
                            flip=flip,
                        )
                        if not np.isfinite(a_next_flat).all():
                            diverged = True
                            a_next_flat = np.nan_to_num(
                                a_next_flat,
                                nan=0.0,
                                posinf=clip_bound / max(dt, 1e-6),
                                neginf=-clip_bound / max(dt, 1e-6),
                            )
                        diff_a = a_next_flat.astype(np.float64) - Xdf.astype(np.float64)
                        deriv_sq_sum += float(np.sum(diff_a * diff_a))
                        deriv_count += int(diff_a.shape[0])
                        prev_a = a_next_flat.reshape(h, w, 2)

                self._send_event(
                    {
                        "event": "progress",
                        "job": "prediction",
                        "current": f + 1,
                        "total": n,
                        "fraction": (f + 1) / max(n, 1),
                        "stage": "free rollout" if free_rollout else "predicting flow",
                    }
                )

            self.pred = pred_arr

            overall = analysis.error_metrics_stack(u, v, self.pred)
            overall["derivative_rmse"] = float(np.sqrt(deriv_sq_sum / max(deriv_count, 1)))
            pf = analysis.per_frame_errors(u, v, self.pred)
            self.last_errors = {
                "overall": {k: float(val) for k, val in overall.items()},
                "per_frame_rmse": [float(x) for x in pf["rmse"]],
                "per_frame_mae": [float(x) for x in pf["mae"]],
                "frame_indices": list(range(1, n + 1)),
                "free_rollout": free_rollout,
                "diverged": diverged,
            }
            corr_val = float(overall.get("correlation_mag", 0.0))
            mode_note = "free rollout" + (" (clipped)" if diverged else "") if free_rollout else "1-step"
            self.history.log(
                "prediction",
                {"flip": flip, "free_rollout": free_rollout, "diverged": diverged},
                notes=f"[{mode_note}] RMSE {overall.get('rmse', 0.0):.4g} m/s, corr {corr_val:.3f}",
            )
            return dict(self.last_errors)

        return self._run_job("prediction", _work, as_async)

    # ------------------------------------------------------------------
    #  Uncertainty quantification & out-of-distribution checks
    # ------------------------------------------------------------------
    def rpc_run_reliability(self, params: dict[str, Any]) -> dict[str, Any]:
        """Ensemble-SINDy UQ with conformal calibration plus feature OOD.

        Params: ``n_models`` (8), ``train_fraction`` (0.7), ``pixels_per_frame``
        (2500), ``map_frame`` (default: the most unfamiliar test frame),
        ``flip`` (False), ``async``.
        """
        if not self.mmap_paths:
            raise RuntimeError("Run optical flow first.")
        as_async = bool(params.get("async", False))
        cfg = self._make_sindy_cfg(params.get("config", {}))
        mf = params.get("map_frame")

        def _work() -> dict[str, Any]:
            u, v, _ = self._open_mmaps()
            dt = 1.0 / float(self.of_result.get("FPS", 30.0))

            def _prog(frac: float, stage: str) -> None:
                self._send_event(
                    {"event": "progress", "job": "reliability", "current": int(frac * 100),
                     "total": 100, "fraction": frac, "stage": stage}
                )

            rel = reliability.sindy_reliability(
                u,
                v,
                dt,
                float(self.meters_per_pixel),
                cfg,
                self._frame_features,
                n_models=int(params.get("n_models", 8)),
                train_fraction=float(params.get("train_fraction", 0.7)),
                pixels_per_frame=int(params.get("pixels_per_frame", 2500)),
                flip=bool(params.get("flip", False)),
                map_frame=(int(mf) - 1) if mf is not None else None,
                progress=_prog,
                cancelled=self._cancel_event.is_set,
            )
            pngs = {
                "timeline_png": plots.render_uq_timeline(self._next_png("uq_timeline"), rel)["png"],
                "coefficients_png": plots.render_uq_coefficients(self._next_png("uq_coefficients"), rel)["png"],
                "ood_png": plots.render_ood_timeline(self._next_png("ood_timeline"), rel)["png"],
                "maps_png": plots.render_reliability_maps(
                    self._next_png("uq_maps"), rel, float(self.meters_per_pixel)
                )["png"],
            }
            out = {k: val for k, val in rel.items() if k != "maps"}
            out.update(pngs)
            out["map_frame"] = int(rel["map_frame"]) + 1
            self.last_reliability = out
            self.history.log(
                "reliability",
                {"n_models": out["n_models"], "train_fraction": params.get("train_fraction", 0.7)},
                notes=out["summary"],
            )
            return out

        return self._run_job("reliability", _work, as_async)

    # ------------------------------------------------------------------
    #  Visualization & Physics Analysis
    # ------------------------------------------------------------------
    def rpc_render_plot(self, params: dict[str, Any]) -> dict[str, Any]:
        kind = str(params.get("kind", "quiver"))
        frame_idx = int(params.get("frame_idx", 0))
        u_mm, v_mm, fr_mm = self._open_mmaps()
        n = u_mm.shape[0]
        frame_idx = max(0, min(frame_idx, n - 1))
        u = np.asarray(u_mm[frame_idx], dtype=np.float32)
        v = np.asarray(v_mm[frame_idx], dtype=np.float32)
        frame = np.asarray(fr_mm[frame_idx])
        mpp = self.meters_per_pixel
        out_png = self._next_png(f"plot_{kind}")

        if kind == "quiver":
            pu = self.pred[frame_idx, ..., 0] if self.pred is not None else None
            pv = self.pred[frame_idx, ..., 1] if self.pred is not None else None
            scale = float(params.get("scale", 1.0))
            return plots.render_quiver(out_png, frame, u, v, pu, pv, mpp, frame_idx, scale=scale)
        if kind == "contour":
            mag = analysis.velocity_magnitude(u, v)
            return plots.render_scalar_field(
                out_png,
                mag,
                f"Velocity magnitude |V| · Frame {frame_idx + 1}",
                "m/s",
                mpp,
                cmap="turbo",
                legend_mode=2,
                contour_lines=True,
            )
        if kind == "heatmap":
            mag = analysis.velocity_magnitude(u, v)
            return plots.render_scalar_field(
                out_png,
                mag,
                f"Velocity heatmap |V| · Frame {frame_idx + 1}",
                "m/s",
                mpp,
                cmap="turbo",
                legend_mode=2,
                contour_lines=False,
            )
        if kind == "stream":
            return plots.render_streamlines(out_png, u, v, mpp, frame_idx)
        if kind == "tracers":
            fps = float(self.of_result.get("FPS", 30.0))
            n_particles = int(params.get("n_particles", 120))
            return plots.render_tracers(
                out_png, frame, u_mm, v_mm, mpp, fps, frame_idx, n_particles=n_particles
            )
        if kind == "vorticity":
            w_fld = analysis.vorticity(u, v, dx=mpp, dy=mpp)
            return plots.render_scalar_field(
                out_png,
                w_fld,
                f"Vorticity ω_z · Frame {frame_idx + 1}",
                "1/s",
                mpp,
                cmap="RdBu_r",
                symmetric=True,
                legend_mode=1,
            )
        if kind == "strain":
            s_res = analysis.strain_rate(u, v, dx=mpp, dy=mpp)
            if isinstance(s_res, dict):
                s_fld = s_res.get("magnitude")
                if s_fld is None:
                    s_fld = np.sqrt(
                        2.0 * s_res["Sxx"] ** 2 + 2.0 * s_res["Syy"] ** 2 + 4.0 * s_res["Sxy"] ** 2
                    )
            else:
                s_fld = s_res
            return plots.render_scalar_field(
                out_png,
                s_fld,
                f"Strain rate |S| · Frame {frame_idx + 1}",
                "1/s",
                mpp,
                cmap="inferno",
                legend_mode=4,
            )
        if kind == "divergence":
            div_fld = analysis.divergence(u, v, dx=mpp, dy=mpp)
            return plots.render_scalar_field(
                out_png,
                div_fld,
                f"Divergence div(V) · Frame {frame_idx + 1}",
                "1/s",
                mpp,
                cmap="RdBu_r",
                symmetric=True,
                legend_mode=1,
            )
        if kind == "pod":
            mag_stack = np.hypot(np.asarray(u_mm), np.asarray(v_mm))
            n_modes = min(int(params.get("n_modes", 6)), max(1, n))
            pod_res = analysis.pod_decompose(mag_stack, n_modes=n_modes)
            return plots.render_pod_modes(out_png, pod_res, mpp)
        if kind == "dmd":
            if n < 2:
                raise ValueError("DMD requires at least 2 optical-flow frames.")
            mag_stack = np.hypot(np.asarray(u_mm), np.asarray(v_mm))
            n_modes = min(int(params.get("n_modes", 4)), max(1, n - 1))
            dt = 1.0 / float(self.of_result.get("FPS", 30.0))
            dmd_res = analysis.dmd_decompose(mag_stack, n_modes=n_modes, dt=dt)
            return plots.render_dmd_modes(out_png, dmd_res, shape=u.shape)
        if kind == "spectrum":
            sp = analysis.energy_spectrum(u, v, dx=mpp, dy=mpp)
            fps = float(self.of_result.get("FPS", 30.0))
            center_series = np.hypot(
                np.asarray(u_mm[:, u.shape[0] // 2, u.shape[1] // 2]),
                np.asarray(v_mm[:, u.shape[0] // 2, u.shape[1] // 2]),
            )
            tp = analysis.temporal_spectrum(center_series, fs=fps)
            ke_val = float(sp.get("kolmogorov_exponent", 0.0))
            return {
                "spatial_k": [float(x) for x in sp["k"][:120]],
                "spatial_E": [float(x) for x in sp["E"][:120]],
                "kolmogorov_exponent": ke_val if np.isfinite(ke_val) else 0.0,
                "temporal_f": [float(x) for x in tp["freq"][:120]],
                "temporal_P": [float(x) for x in tp["psd"][:120]],
            }
        raise ValueError(f"Unknown plot kind: {kind!r}")

    def rpc_get_turbulence_stats(self, params: dict[str, Any]) -> dict[str, Any]:
        u_mm, v_mm, _ = self._open_mmaps()
        frame_idx = max(0, min(int(params.get("frame_idx", 0)), u_mm.shape[0] - 1))
        nu = float(params.get("nu", 1e-6))
        length_scale = float(params.get("length_scale", 1.0))
        u = np.asarray(u_mm[frame_idx], dtype=np.float32)
        v = np.asarray(v_mm[frame_idx], dtype=np.float32)
        stats = analysis.turbulence_statistics(u, v, nu=nu, length_scale=length_scale)
        ke = float(np.mean(analysis.kinetic_energy(u, v)))
        noise = quality.estimate_noise(analysis.velocity_magnitude(u, v))
        out = {k: float(val) for k, val in stats.items()}
        out["mean_ke"] = ke
        out["noise_sigma"] = float(noise["noise_sigma"])
        out["snr_db"] = float(noise["snr_db"])
        return out

    def rpc_get_data_table(self, params: dict[str, Any]) -> dict[str, Any]:
        u_mm, v_mm, _ = self._open_mmaps()
        frame_idx = max(0, min(int(params.get("frame_idx", 0)), u_mm.shape[0] - 1))
        limit = int(params.get("limit", 120))
        u = np.asarray(u_mm[frame_idx])
        v = np.asarray(v_mm[frame_idx])
        h, w = u.shape
        step = max(1, int(np.sqrt((h * w) / max(limit, 1))))
        rows = []
        for y in range(0, h, step):
            for x in range(0, w, step):
                if len(rows) >= limit:
                    break
                row = {
                    "x": int(x),
                    "y": int(y),
                    "u": float(u[y, x]),
                    "v": float(v[y, x]),
                    "speed": float(np.hypot(u[y, x], v[y, x])),
                }
                if self.pred is not None:
                    row["pred_u"] = float(self.pred[frame_idx, y, x, 0])
                    row["pred_v"] = float(self.pred[frame_idx, y, x, 1])
                rows.append(row)
            if len(rows) >= limit:
                break
        return {"frame_idx": frame_idx, "rows": rows, "total_pixels": int(h * w)}

    # ------------------------------------------------------------------
    #  Virtual Point & Line Probes
    # ------------------------------------------------------------------
    def rpc_probe_point(self, params: dict[str, Any]) -> dict[str, Any]:
        u_mm, v_mm, _ = self._open_mmaps()
        n, h, w = u_mm.shape
        x_frac = float(np.clip(float(params.get("x_frac", 0.5)), 0.0, 1.0))
        y_frac = float(np.clip(float(params.get("y_frac", 0.5)), 0.0, 1.0))
        length_scale = max(float(params.get("length_scale", 0.1)), 1e-9)

        px = int(round(x_frac * max(w - 1, 0)))
        py = int(round(y_frac * max(h - 1, 0)))
        mpp = max(float(self.meters_per_pixel), 1e-9)
        fps = max(float(self.of_result.get("FPS", 30.0)), 1e-6)
        dt = 1.0 / fps

        t_axis = np.arange(n, dtype=np.float64) * dt
        u_t = np.nan_to_num(np.asarray(u_mm[:, py, px], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        v_t = np.nan_to_num(np.asarray(v_mm[:, py, px], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        speed_t = np.hypot(u_t, v_t)

        # Out-of-plane vorticity omega_z = dv/dx - du/dy at (py, px)
        if w >= 2:
            if 0 < px < w - 1:
                dv_dx = (
                    np.asarray(v_mm[:, py, px + 1], dtype=np.float64)
                    - np.asarray(v_mm[:, py, px - 1], dtype=np.float64)
                ) / (2.0 * mpp)
            elif px == 0:
                dv_dx = (
                    np.asarray(v_mm[:, py, 1], dtype=np.float64)
                    - np.asarray(v_mm[:, py, 0], dtype=np.float64)
                ) / mpp
            else:
                dv_dx = (
                    np.asarray(v_mm[:, py, -1], dtype=np.float64)
                    - np.asarray(v_mm[:, py, -2], dtype=np.float64)
                ) / mpp
        else:
            dv_dx = np.zeros(n, dtype=np.float64)

        if h >= 2:
            if 0 < py < h - 1:
                du_dy = (
                    np.asarray(u_mm[:, py + 1, px], dtype=np.float64)
                    - np.asarray(u_mm[:, py - 1, px], dtype=np.float64)
                ) / (2.0 * mpp)
            elif py == 0:
                du_dy = (
                    np.asarray(u_mm[:, 1, px], dtype=np.float64)
                    - np.asarray(u_mm[:, 0, px], dtype=np.float64)
                ) / mpp
            else:
                du_dy = (
                    np.asarray(u_mm[:, -1, px], dtype=np.float64)
                    - np.asarray(u_mm[:, -2, px], dtype=np.float64)
                ) / mpp
        else:
            du_dy = np.zeros(n, dtype=np.float64)

        vort_t = np.nan_to_num(dv_dx - du_dy, nan=0.0, posinf=0.0, neginf=0.0)

        sig = speed_t - float(np.mean(speed_t)) if n > 0 else speed_t
        if n >= 4 and float(np.std(sig)) > 1e-12:
            freqs = np.fft.rfftfreq(n, d=dt)
            amps = np.abs(np.fft.rfft(sig))
            if amps.size > 1:
                dom_idx = 1 + int(np.argmax(amps[1:]))
                f_dom_hz = float(freqs[dom_idx])
            else:
                f_dom_hz = 0.0
        else:
            f_dom_hz = 0.0

        u_mean = float(np.mean(speed_t)) if n > 0 else 0.0
        strouhal = float(f_dom_hz * length_scale / max(u_mean, 1e-9))

        return {
            "px": px,
            "py": py,
            "x_m": float(px * mpp),
            "y_m": float(py * mpp),
            "x_frac": x_frac,
            "y_frac": y_frac,
            "t": [float(val) for val in t_axis],
            "u": [float(val) for val in u_t],
            "v": [float(val) for val in v_t],
            "speed": [float(val) for val in speed_t],
            "vorticity": [float(val) for val in vort_t],
            "f_dom_hz": f_dom_hz,
            "strouhal": strouhal,
            "mean_speed": u_mean,
            "length_scale": length_scale,
        }

    def rpc_probe_line(self, params: dict[str, Any]) -> dict[str, Any]:
        u_mm, v_mm, _ = self._open_mmaps()
        n, h, w = u_mm.shape
        frame_idx = max(0, min(int(params.get("frame_idx", 0)), n - 1))
        n_samples = max(2, int(params.get("n_samples", 64)))
        x0_frac = float(np.clip(float(params.get("x0_frac", 0.1)), 0.0, 1.0))
        y0_frac = float(np.clip(float(params.get("y0_frac", 0.5)), 0.0, 1.0))
        x1_frac = float(np.clip(float(params.get("x1_frac", 0.9)), 0.0, 1.0))
        y1_frac = float(np.clip(float(params.get("y1_frac", 0.5)), 0.0, 1.0))

        mpp = max(float(self.meters_per_pixel), 1e-9)
        x0 = x0_frac * max(w - 1, 0)
        y0 = y0_frac * max(h - 1, 0)
        x1 = x1_frac * max(w - 1, 0)
        y1 = y1_frac * max(h - 1, 0)

        xs = np.linspace(x0, x1, n_samples, dtype=np.float64)
        ys = np.linspace(y0, y1, n_samples, dtype=np.float64)

        uf = np.nan_to_num(np.asarray(u_mm[frame_idx], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        vf = np.nan_to_num(np.asarray(v_mm[frame_idx], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        u_s = plots._bilinear_sample(uf, xs, ys)
        v_s = plots._bilinear_sample(vf, xs, ys)
        speed_s = np.hypot(u_s, v_s)

        length_m = float(np.hypot(x1 - x0, y1 - y0) * mpp)
        s_m = np.linspace(0.0, length_m, n_samples, dtype=np.float64)

        return {
            "frame_idx": frame_idx,
            "s_m": [float(val) for val in s_m],
            "u": [float(val) for val in u_s],
            "v": [float(val) for val in v_s],
            "speed": [float(val) for val in speed_s],
            "peak_speed": float(np.max(speed_s)),
            "mean_speed": float(np.mean(speed_s)),
            "length_m": length_m,
            "x0_frac": x0_frac,
            "y0_frac": y0_frac,
            "x1_frac": x1_frac,
            "y1_frac": y1_frac,
        }

    # ------------------------------------------------------------------
    #  ML Models
    # ------------------------------------------------------------------
    def rpc_get_ml_models(self, params: dict[str, Any]) -> dict[str, Any]:
        has_torch = ml_models.torch_available()
        specs = ML_MODEL_SPECS
        if os.environ.get("TR_ANDROID") == "1" and not has_torch:
            specs = [m for m in ML_MODEL_SPECS if not m.get("requires_torch", False)]
        return {
            "torch_available": has_torch,
            "gpu_available": ml_models.gpu_available(),
            "models": specs,
        }

    def rpc_run_ml_model(self, params: dict[str, Any]) -> dict[str, Any]:
        model_key = str(params.get("model_key", "causal"))
        mparams = params.get("params") or {}
        as_async = bool(params.get("async", False))

        def _working_grid(
            u_mm: np.memmap, v_mm: np.memmap, max_side: int = 48, max_frames: int = 64
        ) -> tuple[np.ndarray, np.ndarray, list[int]]:
            """Build a memory-bounded, aspect-preserving Eulerian working grid."""
            n_tot, h0, w0 = u_mm.shape
            # Uniform integer stride so temporal models (FNO, ConvLSTM,
            # AE-SINDy) learn one fixed time step that inference can reproduce.
            stride = max(1, int(np.ceil((n_tot - 1) / max(max_frames - 1, 1)))) if n_tot > max_frames else 1
            f_idx = list(range(0, n_tot, stride))[:max_frames]
            scale = min(1.0, float(max_side) / float(max(h0, w0, 1)))
            gw = max(4, int(round(w0 * scale)))
            gh = max(4, int(round(h0 * scale)))
            u_g = np.empty((len(f_idx), gh, gw), dtype=np.float32)
            v_g = np.empty((len(f_idx), gh, gw), dtype=np.float32)
            for out_i, src_i in enumerate(f_idx):
                uf = np.asarray(u_mm[src_i], dtype=np.float32)
                vf = np.asarray(v_mm[src_i], dtype=np.float32)
                if gh != h0 or gw != w0:
                    u_g[out_i] = cv2.resize(uf, (gw, gh), interpolation=cv2.INTER_AREA)
                    v_g[out_i] = cv2.resize(vf, (gw, gh), interpolation=cv2.INTER_AREA)
                else:
                    u_g[out_i] = uf
                    v_g[out_i] = vf
            return u_g, v_g, f_idx

        def _work() -> dict[str, Any]:
            u_mm, v_mm, _ = self._open_mmaps()
            n, h, w = u_mm.shape
            mid = n // 2

            def _log(msg: str) -> None:
                self._send_event({"event": "log", "job": "ml", "message": msg})

            if model_key in ("pod_ridge", "mlp_surrogate", "rf_sensor"):
                from sklearn.ensemble import RandomForestRegressor
                from sklearn.linear_model import Ridge
                from sklearn.neural_network import MLPRegressor
                from sklearn.preprocessing import StandardScaler

                u_g, v_g, _f_idx = _working_grid(u_mm, v_mm, max_side=48, max_frames=64)
                ng, hg, wg = u_g.shape
                if ng < 5:
                    raise RuntimeError(f"{model_key} requires at least 5 optical-flow frames.")
                snaps = np.concatenate(
                    [u_g.reshape(ng, -1), v_g.reshape(ng, -1)], axis=1
                ).astype(np.float64)
                mean_snap = snaps.mean(axis=0, keepdims=True)
                centered = snaps - mean_snap

                n_train = max(3, int(round(0.75 * ng)))
                if n_train >= ng:
                    n_train = ng - 1
                eval_idx = ng - 1

                # Fit POD basis strictly on training frames (no data leakage into held-out test frame)
                u_svd, s_svd, vt_svd = np.linalg.svd(centered[:n_train], full_matrices=False)
                req_modes = max(1, int(mparams.get("n_modes", 12)))
                n_modes = min(req_modes, vt_svd.shape[0], n_train - 1)
                n_modes = max(1, n_modes)
                basis = vt_svd[:n_modes]  # (n_modes, 2*hg*wg)
                coeffs = centered @ basis.T  # (ng, n_modes)
                energy = float(np.sum(s_svd[:n_modes] ** 2) / max(np.sum(s_svd ** 2), 1e-12))

                losses: list[float] = []
                extra_metrics: dict[str, Any] = {"pod_energy_pct": round(energy * 100.0, 2)}

                if model_key == "pod_ridge":
                    alpha = max(1e-8, float(mparams.get("alpha", 0.1)))
                    lags = max(1, min(int(mparams.get("lags", 2)), max(1, n_train - 2)))
                    X_tr = np.array(
                        [coeffs[t - lags : t].ravel() for t in range(lags, n_train)],
                        dtype=np.float64,
                    )
                    Y_tr = coeffs[lags:n_train]
                    scaler = StandardScaler()
                    X_tr_s = scaler.fit_transform(X_tr)
                    reg = Ridge(alpha=alpha)
                    reg.fit(X_tr_s, Y_tr)

                    # Evaluate free autoregressive rollout across held-out frames
                    hist = list(coeffs[n_train - lags : n_train])
                    pred_coeffs = []
                    for t in range(n_train, ng):
                        if self._cancel_event.is_set():
                            raise RuntimeError("ML job cancelled.")
                        x_in = np.concatenate(hist[-lags:], axis=0)[None, :]
                        c_next = reg.predict(scaler.transform(x_in))[0]
                        pred_coeffs.append(c_next)
                        hist.append(c_next)
                        rec_t = (c_next @ basis + mean_snap[0]).reshape(2, hg, wg)
                        act_t = np.hypot(u_g[t], v_g[t])
                        prd_t = np.hypot(rec_t[0], rec_t[1])
                        losses.append(float(np.sqrt(np.mean((act_t - prd_t) ** 2))))
                        self._send_event(
                            {
                                "event": "progress",
                                "job": "ml",
                                "current": t - n_train + 1,
                                "total": max(1, ng - n_train),
                                "fraction": (t - n_train + 1) / max(1, ng - n_train),
                                "stage": "POD-Ridge rollout",
                            }
                        )
                    rec_eval = (pred_coeffs[-1] @ basis + mean_snap[0]).reshape(2, hg, wg)
                    pred_u, pred_v = rec_eval[0], rec_eval[1]
                    title = "POD-Ridge"
                    note = f" (free rollout over {ng - n_train} held-out frames, {n_modes} POD modes)"

                elif model_key == "mlp_surrogate":
                    hidden = max(8, min(256, int(mparams.get("hidden", 64))))
                    max_iter = max(20, min(1000, int(mparams.get("max_iter", 200))))
                    alpha = max(1e-7, float(mparams.get("alpha", 0.001)))
                    X_tr = coeffs[: n_train - 1]
                    Y_tr = coeffs[1:n_train]
                    x_scaler = StandardScaler()
                    y_scaler = StandardScaler()
                    X_tr_s = x_scaler.fit_transform(X_tr)
                    Y_tr_s = y_scaler.fit_transform(Y_tr)
                    mlp = MLPRegressor(
                        hidden_layer_sizes=(hidden, hidden),
                        activation="tanh",
                        alpha=alpha,
                        max_iter=max_iter,
                        random_state=42,
                        early_stopping=False,
                    )
                    self._send_event(
                        {
                            "event": "progress",
                            "job": "ml",
                            "current": 1,
                            "total": 2,
                            "fraction": 0.4,
                            "stage": "Training MLP surrogate",
                        }
                    )
                    mlp.fit(X_tr_s, Y_tr_s)
                    losses = [float(x) for x in getattr(mlp, "loss_curve_", [])]
                    c_pred_s = mlp.predict(x_scaler.transform(coeffs[eval_idx - 1 : eval_idx]))[0]
                    c_pred = y_scaler.inverse_transform(c_pred_s[None, :])[0]
                    rec_eval = (c_pred @ basis + mean_snap[0]).reshape(2, hg, wg)
                    pred_u, pred_v = rec_eval[0], rec_eval[1]
                    title = "MLP Surrogate"
                    note = f" (held-out frame {eval_idx + 1}/{ng}, {n_modes} POD modes, {len(losses)} epochs)"

                else:  # rf_sensor
                    n_sensors = max(4, min(hg * wg, int(mparams.get("n_sensors", 32))))
                    n_est = max(5, min(200, int(mparams.get("n_estimators", 40))))
                    max_depth = max(2, min(30, int(mparams.get("max_depth", 12))))
                    s_idx = _deeponet_sensor_idx(hg, wg, n_sensors)
                    X_sens = np.concatenate(
                        [u_g.reshape(ng, -1)[:, s_idx], v_g.reshape(ng, -1)[:, s_idx]],
                        axis=1,
                    ).astype(np.float64)
                    self._send_event(
                        {
                            "event": "progress",
                            "job": "ml",
                            "current": 1,
                            "total": 2,
                            "fraction": 0.4,
                            "stage": "Fitting Random Forest",
                        }
                    )
                    rf = RandomForestRegressor(
                        n_estimators=n_est,
                        max_depth=max_depth,
                        random_state=42,
                        n_jobs=1,
                    )
                    rf.fit(X_sens[:n_train], coeffs[:n_train])
                    # Track held-out reconstruction RMSE across held-out frames
                    for t in range(n_train, ng):
                        c_t = rf.predict(X_sens[t : t + 1])[0]
                        rec_t = (c_t @ basis + mean_snap[0]).reshape(2, hg, wg)
                        act_t = np.hypot(u_g[t], v_g[t])
                        prd_t = np.hypot(rec_t[0], rec_t[1])
                        losses.append(float(np.sqrt(np.mean((act_t - prd_t) ** 2))))
                    c_eval = rf.predict(X_sens[eval_idx : eval_idx + 1])[0]
                    rec_eval = (c_eval @ basis + mean_snap[0]).reshape(2, hg, wg)
                    pred_u, pred_v = rec_eval[0], rec_eval[1]
                    title = "RF Sensor Reconstructor"
                    note = f" (held-out frame, {len(s_idx)} sensors, {n_est} trees)"

                actual_mag = np.hypot(u_g[eval_idx], v_g[eval_idx])
                pred_mag = np.hypot(pred_u, pred_v)
                out_png = self._next_png(f"ml_{model_key}")
                plots.render_ml_comparison(out_png, actual_mag, pred_mag, title)
                rmse = float(np.sqrt(np.mean((actual_mag - pred_mag) ** 2)))
                mean_mag = np.mean(np.hypot(u_g, v_g), axis=0)
                base_rmse = float(np.sqrt(np.mean((actual_mag - mean_mag) ** 2)))
                self.last_ml_key = model_key
                self.last_ml_model = None
                _log(f"{title} complete · RMSE={rmse:.4g} m/s · baseline={base_rmse:.4g} m/s")
                return {
                    "model_key": model_key,
                    "metrics": {
                        "rmse": rmse,
                        "mean_field_rmse": base_rmse,
                        **extra_metrics,
                    },
                    "loss_history": losses,
                    "plot_png": out_png,
                    "summary": f"{title} complete ({wg}×{hg} grid){note} · RMSE={rmse:.4g} m/s · mean-field baseline {base_rmse:.4g} m/s",
                }

            if model_key == "causal":
                if n < 4:
                    raise RuntimeError("Granger / Causal SINDy requires at least 4 flow frames.")
                max_lag = int(mparams.get("max_lag", 4))
                eff_lag = min(max_lag, max(1, (n - 3) // 2))
                u_mean = np.array([float(np.mean(u_mm[i])) for i in range(n)], dtype=np.float64)
                v_mean = np.array([float(np.mean(v_mm[i])) for i in range(n)], dtype=np.float64)
                g_uv = ml_models.granger_causality(u_mean, v_mean, max_lag=eff_lag, return_pvalue=True)
                g_vu = ml_models.granger_causality(v_mean, u_mean, max_lag=eff_lag, return_pvalue=True)
                f_uv, p_uv = (float(g_uv[0]), float(g_uv[1])) if isinstance(g_uv, tuple) else (float(g_uv), 1.0)
                f_vu, p_vu = (float(g_vu[0]), float(g_vu[1])) if isinstance(g_vu, tuple) else (float(g_vu), 1.0)
                sindy_summary: Any = {}
                if self.sindy_model is not None and self.sindy_result and self.sindy_result.get("coefficients") is not None:
                    try:
                        lib_names = list(self.sindy_model.get_feature_names())
                    except Exception:
                        lib_names = [f"t{i}" for i in range(self.sindy_result["coefficients"].shape[1])]
                    sindy_summary = ml_models.causal_sindy_summary(
                        self.sindy_result["coefficients"], lib_names
                    )
                _log(f"Granger u→v F={f_uv:.3f} (p={p_uv:.3g}), v→u F={f_vu:.3f} (p={p_vu:.3g})")
                self.last_ml_key = "causal"
                self.last_ml_model = None
                return {
                    "model_key": "causal",
                    "metrics": {
                        "granger_u_to_v": f_uv,
                        "granger_v_to_u": f_vu,
                        "p_u_to_v": p_uv,
                        "p_v_to_u": p_vu,
                    },
                    "loss_history": [],
                    "summary": f"Granger causality (lag={eff_lag}): u→v F={f_uv:.3f} (p={p_uv:.3g}), v→u F={f_vu:.3f} (p={p_vu:.3g})",
                    "causal_terms": sindy_summary,
                }

            if model_key == "ensemble":
                n_models = max(2, int(mparams.get("n_models", 5)))
                thresh = float(mparams.get("threshold", 0.07))
                _, _, names, dt = self._ensure_sindy_dataset(max_samples=20000)
                # Rows per frame, so the bootstrap can resample whole frames
                # (block bootstrap). Pixels of one frame are strongly
                # correlated; resampling single rows made every ensemble member
                # nearly identical and the reported uncertainty ~0.
                dx_e = float(self.meters_per_pixel)
                per_f = max(64, 20000 // max(n, 1))
                rng_rows = np.random.default_rng(42)
                frame_rows: list[tuple[np.ndarray, np.ndarray]] = []
                for f_e in range(n):
                    Xf_e, Xdf_e = self._frame_features(u_mm, v_mm, f_e, dt, dx=dx_e, dy=dx_e)
                    ok_e = np.all(np.isfinite(Xf_e), axis=1) & np.all(np.isfinite(Xdf_e), axis=1)
                    Xf_e, Xdf_e = Xf_e[ok_e], Xdf_e[ok_e]
                    if Xf_e.shape[0] > per_f:
                        sel_e = rng_rows.choice(Xf_e.shape[0], size=per_f, replace=False)
                        Xf_e, Xdf_e = Xf_e[sel_e], Xdf_e[sel_e]
                    if Xf_e.shape[0]:
                        frame_rows.append((Xf_e.astype(np.float32), Xdf_e.astype(np.float32)))
                if not frame_rows:
                    raise RuntimeError("No valid flow samples for the ensemble.")
                dx = float(self.meters_per_pixel)
                eval_f = max(1, mid) if n >= 2 else 0
                Xf_curr, _ = self._frame_features(u_mm, v_mm, eval_f, dt, dx=dx, dy=dx)
                Xf_prev = (
                    self._frame_features(u_mm, v_mm, eval_f - 1, dt, dx=dx, dy=dx)[0]
                    if eval_f >= 1
                    else None
                )
                u_prev_f = np.asarray(u_mm[eval_f - 1], dtype=np.float32) if eval_f >= 1 else np.asarray(u_mm[0], dtype=np.float32)
                v_prev_f = np.asarray(v_mm[eval_f - 1], dtype=np.float32) if eval_f >= 1 else np.asarray(v_mm[0], dtype=np.float32)
                u_eval_f = np.asarray(u_mm[eval_f], dtype=np.float32)
                v_eval_f = np.asarray(v_mm[eval_f], dtype=np.float32)
                preds = []
                models_e = []
                n_fr = len(frame_rows)
                for idx in range(n_models):
                    if self._cancel_event.is_set():
                        raise RuntimeError("ML job cancelled.")
                    rng = np.random.default_rng(1000 + idx)
                    pick = rng.integers(0, n_fr, size=n_fr)
                    Xb = np.concatenate([frame_rows[k][0] for k in pick], axis=0)
                    Xdb = np.concatenate([frame_rows[k][1] for k in pick], axis=0)
                    cfg = sindy_core.SINDyConfig(degree=2, threshold=thresh, batch_size=max(20000, Xb.shape[0]))
                    fit = sindy_core.fit_sindy(Xb, Xdb, dt, cfg, feature_names=names, random_state=idx)
                    models_e.append(fit["model"])
                    if Xf_prev is not None:
                        a_prev = sindy_core.predict_sindy(fit["model"], Xf_prev, flip=False).reshape(h, w, 2)
                        a_curr = sindy_core.predict_sindy(fit["model"], Xf_curr, flip=False).reshape(h, w, 2)
                        pu, pv = sindy_core.integrate_velocity_step(
                            u_prev_f, v_prev_f, a_prev, a_curr, dt
                        )
                        preds.append(np.stack([pu, pv], axis=-1))
                    else:
                        preds.append(np.stack([u_eval_f, v_eval_f], axis=-1))
                    self._send_event(
                        {
                            "event": "progress",
                            "job": "ml",
                            "current": idx + 1,
                            "total": n_models,
                            "fraction": (idx + 1) / max(n_models, 1),
                            "stage": "ensemble",
                        }
                    )
                stack = np.stack(preds, axis=0)
                mean_pred = np.mean(stack, axis=0)
                std_epi = np.std(stack, axis=0)
                # Bagging only measures parameter (epistemic) spread; the SINDy
                # model-form error dominates. Calibrate an aleatoric term from
                # the ensemble-mean one-step error on other frames, per pixel.
                cal_frames = [f_c for f_c in np.linspace(1, n - 1, min(8, max(n - 1, 1))).astype(int).tolist()
                              if f_c != eval_f and f_c >= 1]
                res_sq = []
                for f_c in cal_frames:
                    Xc_prev = self._frame_features(u_mm, v_mm, f_c - 1, dt, dx=dx, dy=dx)[0]
                    Xc_curr = self._frame_features(u_mm, v_mm, f_c, dt, dx=dx, dy=dx)[0]
                    up_c = np.asarray(u_mm[f_c - 1], dtype=np.float32)
                    vp_c = np.asarray(v_mm[f_c - 1], dtype=np.float32)
                    pc = []
                    for mdl in models_e:
                        ap = sindy_core.predict_sindy(mdl, Xc_prev, flip=False).reshape(h, w, 2)
                        ac = sindy_core.predict_sindy(mdl, Xc_curr, flip=False).reshape(h, w, 2)
                        pc.append(np.stack(sindy_core.integrate_velocity_step(up_c, vp_c, ap, ac, dt), axis=-1))
                    pm = np.mean(pc, axis=0)
                    res_sq.append((np.asarray(u_mm[f_c], np.float32) - pm[..., 0]) ** 2
                                  + (np.asarray(v_mm[f_c], np.float32) - pm[..., 1]) ** 2)
                if res_sq:
                    sig_al = np.sqrt(0.5 * np.mean(res_sq, axis=0))
                    sig_al = np.nan_to_num(sig_al)
                else:
                    sig_al = np.zeros((h, w), np.float32)
                std_pred = np.sqrt(std_epi ** 2 + sig_al[..., None] ** 2)
                actual_mag = np.hypot(u_eval_f, v_eval_f)
                pred_mag = np.hypot(mean_pred[..., 0], mean_pred[..., 1])
                out_png = self._next_png("ml_ensemble")
                plots.render_ml_comparison(out_png, actual_mag, pred_mag, "Ensemble mean")
                err = analysis.error_metrics(
                    u_eval_f, v_eval_f, mean_pred[..., 0], mean_pred[..., 1]
                )
                sig_mag = np.hypot(
                    np.ascontiguousarray(std_pred[..., 0]),
                    np.ascontiguousarray(std_pred[..., 1]),
                )
                err_mag = np.hypot(u_eval_f - mean_pred[..., 0], v_eval_f - mean_pred[..., 1])
                coverage = float(np.mean(err_mag <= 2.0 * sig_mag))
                self.last_ml_key = "ensemble"
                self.last_ml_model = None
                return {
                    "model_key": "ensemble",
                    "metrics": {
                        "rmse": float(err["rmse"]),
                        "mean_std": float(np.mean(std_pred)),
                        "max_std": float(np.max(std_pred)),
                        "coverage_2sigma": coverage,
                        "epistemic_std": float(np.mean(std_epi)),
                    },
                    "loss_history": [],
                    "plot_png": out_png,
                    "summary": (
                        f"Ensemble ({n_models} models, frame bootstrap): RMSE={err['rmse']:.4g} m/s, "
                        f"mean σ={float(np.mean(std_pred)):.4g} m/s (epistemic {float(np.mean(std_epi)):.2g}), "
                        f"error within 2σ at {coverage:.0%} of points"
                    ),
                }

            # All remaining models require PyTorch
            if not ml_models.torch_available():
                raise RuntimeError(
                    f"Model '{model_key}' requires PyTorch (not installed in this environment)."
                )

            device = "cuda" if ml_models.gpu_available() else "cpu"
            losses: list[float] = []

            def _cb(step: int, total: int, loss: float) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("ML job cancelled.")
                losses.append(float(loss))
                self._send_event(
                    {
                        "event": "progress",
                        "job": "ml",
                        "current": step,
                        "total": total,
                        "fraction": step / max(total, 1),
                        "stage": model_key,
                    }
                )

            grid_side = (
                64 if model_key in ("pinn", "deeponet")
                else (48 if model_key == "fno" else (32 if model_key == "convlstm" else 40))
            )
            u_g, v_g, f_idx_g = _working_grid(u_mm, v_mm, max_side=grid_side, max_frames=32)
            extra_metrics: dict[str, float] = {}
            extra_note = ""
            stride_g = int(f_idx_g[1] - f_idx_g[0]) if len(f_idx_g) > 1 else 1
            fps_g = float(self.of_result.get("FPS", 30.0) or 30.0)
            compare_note = ""
            ng, hg, wg = u_g.shape
            mid_g = ng // 2
            grid_note = f" ({wg}×{hg} working grid)" if (hg != h or wg != w) else ""
            _log(f"Training {model_key.upper()} on {ng} frames × {wg}×{hg} ({device})…")

            if model_key == "pinn":
                import torch

                net = ml_models.PINNFlowNet(
                    hidden=int(mparams.get("hidden", 64)),
                    layers=int(mparams.get("layers", 4)),
                    nu=float(mparams.get("nu", 1.5e-5)),
                    lr=float(mparams.get("lr", 0.002)),
                    device=device,
                )
                # Physical scales: the flow grid has the ROI's pixel size, so the
                # field of view is (w, h) px x metres-per-pixel; time spans all frames.
                fps = float(self.of_result.get("FPS", 30.0) or 30.0)
                n_tot = int(n)
                net.set_scales(
                    Lx=w * float(self.meters_per_pixel),
                    Ly=h * float(self.meters_per_pixel),
                    T_total=max(n_tot, 1) / fps,
                )
                n_samp = min(int(mparams.get("n_samples", 16384)), ng * hg * wg)
                rng = np.random.default_rng(0)
                ti = rng.integers(0, ng, size=n_samp)
                yi = rng.integers(0, hg, size=n_samp)
                xi = rng.integers(0, wg, size=n_samp)
                f_arr = np.asarray(f_idx_g, dtype=np.float64)
                dev = net.device
                # Cell-centred normalised coordinates; t = frame / total frames,
                # the same convention the Inference tab uses.
                x_t = torch.tensor(((xi + 0.5) / wg).reshape(-1, 1), dtype=torch.float32, device=dev)
                y_t = torch.tensor(((yi + 0.5) / hg).reshape(-1, 1), dtype=torch.float32, device=dev)
                t_t = torch.tensor((f_arr[ti] / max(n_tot, 1)).reshape(-1, 1), dtype=torch.float32, device=dev)
                u_t = torch.tensor(u_g[ti, yi, xi].reshape(-1, 1), dtype=torch.float32, device=dev)
                v_t = torch.tensor(v_g[ti, yi, xi].reshape(-1, 1), dtype=torch.float32, device=dev)
                fit_info = net.fit(
                    x_t,
                    y_t,
                    t_t,
                    u_t,
                    v_t,
                    steps=int(mparams.get("steps", 1500)),
                    lambda_data=float(mparams.get("lambda_data", 1.0)),
                    lambda_pde=float(mparams.get("lambda_pde", 0.1)),
                    callback=_cb,
                )
                yy, xx = np.mgrid[0:hg, 0:wg]
                qx = torch.tensor(((xx + 0.5) / wg).reshape(-1, 1), dtype=torch.float32, device=dev)
                qy = torch.tensor(((yy + 0.5) / hg).reshape(-1, 1), dtype=torch.float32, device=dev)
                qt = torch.full((hg * wg, 1), float(f_arr[mid_g] / max(n_tot, 1)), dtype=torch.float32, device=dev)
                pu, pv, _ = net.predict(qx, qy, qt)
                pred_mag = np.hypot(pu.reshape(hg, wg), pv.reshape(hg, wg))
                actual_mag = np.hypot(u_g[mid_g], v_g[mid_g])
                res_rms = net.pde_residual_rms()
                extra_metrics = {
                    "reynolds": float(net.reynolds),
                    "momentum_residual_rms": float(res_rms["momentum_rms"]),
                    "continuity_residual_rms": float(res_rms["continuity_rms"]),
                }
                extra_note = (
                    f" · Re={net.reynolds:.0f} · N-S imbalance {res_rms['momentum_rms']:.0%}"
                    f" · continuity imbalance {res_rms['continuity_rms']:.0%}"
                )
                _log(
                    f"PINN: U={net.U:.4g} m/s, L={net.L_ref:.4g} m, Re={net.reynolds:.1f}; "
                    f"final data loss {fit_info['components'][-1].get('data', 0):.4g}, "
                    f"momentum {fit_info['components'][-1].get('momentum', 0):.4g}, "
                    f"continuity {fit_info['components'][-1].get('continuity', 0):.4g}"
                )
                model_obj = net
            elif model_key == "ae_sindy":
                if ng < 3:
                    raise RuntimeError("Autoencoder-SINDy requires at least 3 flow frames.")
                snaps = np.stack([u_g, v_g], axis=-1).astype(np.float32)  # (N, H, W, 2)
                dt = stride_g / fps_g
                ae = ml_models.AutoencoderSINDy(
                    latent_dim=int(mparams.get("latent_dim", 4)),
                    hidden=int(mparams.get("hidden", 48)),
                    lr=float(mparams.get("lr", 0.002)),
                    epochs=int(mparams.get("epochs", 1500)),
                    threshold=float(mparams.get("threshold", 0.05)),
                    poly_order=int(mparams.get("poly_order", 2)),
                    device=device,
                )
                ae.frame_stride = stride_g
                ae.fit(snaps, dt=dt, callback=_cb)
                compare_note = f" (free rollout, {mid_g} steps from frame 1)"
                traj = ae.predict_trajectory(ng, x0=snaps[0])
                rec = traj[mid_g].reshape(hg, wg, 2)
                pred_mag = np.hypot(rec[..., 0], rec[..., 1])
                actual_mag = np.hypot(u_g[mid_g], v_g[mid_g])
                model_obj = ae
            elif model_key == "fno":
                if ng < 2:
                    raise RuntimeError("FNO-2D requires at least 2 flow frames.")
                data = np.stack([u_g, v_g], axis=1)
                fno = ml_models.FNO2D(
                    modes=int(mparams.get("modes", 6)),
                    width=int(mparams.get("width", 16)),
                    n_layers=int(mparams.get("n_layers", 2)),
                    lr=float(mparams.get("lr", 0.003)),
                    device=device,
                )
                fno.frame_stride = stride_g
                fno.fit(
                    data[:-1],
                    data[1:],
                    epochs=int(mparams.get("epochs", 60)),
                    batch_size=min(int(mparams.get("batch_size", 4)), max(1, ng - 1)),
                    val_frac=0.2 if ng >= 6 else 0.0,
                    callback=_cb,
                )
                target_f = max(1, mid_g)
                pr = fno.predict(data[target_f - 1 : target_f])[0]
                pred_mag = np.hypot(pr[0], pr[1])
                actual_mag = np.hypot(u_g[target_f], v_g[target_f])
                model_obj = fno
            elif model_key == "vae":
                snaps = np.stack([u_g, v_g], axis=1).reshape(ng, -1)
                vae = ml_models.FlowVAE(
                    latent_dim=int(mparams.get("latent_dim", 8)),
                    hidden=int(mparams.get("hidden", 128)),
                    beta=float(mparams.get("beta", 1.0)),
                    lr=float(mparams.get("lr", 0.002)),
                    epochs=int(mparams.get("epochs", 400)),
                    device=device,
                )
                vae.fit(snaps, batch_size=min(int(mparams.get("batch_size", 8)), max(1, ng)), callback=_cb)
                rec = vae.reconstruct(snaps[mid_g : mid_g + 1])[0].reshape(2, hg, wg)
                pred_mag = np.hypot(rec[0], rec[1])
                actual_mag = np.hypot(u_g[mid_g], v_g[mid_g])
                model_obj = vae
            elif model_key == "gan":
                snaps = np.stack([u_g, v_g], axis=1).reshape(ng, -1)
                gan = ml_models.FlowGAN(
                    noise_dim=int(mparams.get("noise_dim", 16)),
                    hidden=int(mparams.get("hidden", 128)),
                    lr=float(mparams.get("lr", 0.0005)),
                    device=device,
                )
                gan.fit(
                    snaps,
                    epochs=int(mparams.get("epochs", 400)),
                    batch_size=min(int(mparams.get("batch_size", 8)), max(1, ng)),
                    callback=_cb,
                )
                # A GAN sample is a new snapshot, not a prediction of a given
                # frame: compare it with its nearest real frame, and report how
                # varied the samples are (near-zero diversity = mode collapse).
                samps = gan.sample(16).reshape(16, 2, hg, wg)
                real = np.stack([u_g, v_g], axis=1)
                samp = samps[0]
                d_all = np.sqrt(np.mean((real - samp[None]) ** 2, axis=(1, 2, 3)))
                near = int(np.argmin(d_all))
                pred_mag = np.hypot(samp[0], samp[1])
                actual_mag = np.hypot(u_g[near], v_g[near])
                mid_g = near
                div = float(np.mean(np.std(np.hypot(samps[:, 0], samps[:, 1]), axis=0)))
                real_div = float(np.mean(np.std(np.hypot(real[:, 0], real[:, 1]), axis=0)))
                extra_metrics["sample_diversity"] = div
                extra_metrics["data_diversity"] = real_div
                compare_note = f" (vs nearest real frame {f_idx_g[near] + 1}; sample spread {div:.3g} vs data {real_div:.3g} m/s)"
                model_obj = gan
            elif model_key == "convlstm":
                horizon = max(1, int(mparams.get("horizon", 1)))
                if ng <= horizon + 1:
                    raise RuntimeError(
                        f"ConvLSTM with horizon={horizon} requires at least {horizon + 2} flow frames (got {ng})."
                    )
                seq = np.stack([u_g, v_g], axis=-1).astype(np.float32)  # (N, H, W, 2)
                cl = ml_models.ConvLSTMSeq(
                    in_ch=2,
                    hidden=int(mparams.get("hidden", 16)),
                    kernel=int(mparams.get("kernel", 3)),
                    lr=float(mparams.get("lr", 0.003)),
                    epochs=int(mparams.get("epochs", 60)),
                    device=device,
                )
                cl.frame_stride = stride_g
                cl.fit(seq, horizon=horizon, callback=_cb)
                target_f = max(2, mid_g)
                pr = cl.predict(seq[:target_f], n_steps=1)[0]
                pred_mag = np.hypot(pr[..., 0], pr[..., 1])
                actual_mag = np.hypot(u_g[target_f], v_g[target_f])
                model_obj = cl
            elif model_key == "deeponet":
                n_sens = min(int(mparams.get("n_sensors", 64)), hg * wg)
                idx = _deeponet_sensor_idx(hg, wg, n_sens)
                # Branch input: u and v at each sensor location.
                U_s = np.concatenate(
                    [u_g.reshape(ng, -1)[:, idx], v_g.reshape(ng, -1)[:, idx]], axis=1
                ).astype(np.float32)
                yy, xx = np.mgrid[0:hg, 0:wg]
                Y_q = np.stack([(xx / max(wg, 1)).ravel(), (yy / max(hg, 1)).ravel()], axis=-1).astype(np.float32)
                S_t = np.stack([u_g.reshape(ng, -1), v_g.reshape(ng, -1)], axis=-1).astype(np.float32)
                # Train on every grid point of every training frame; hold out
                # the evaluation frame so the score measures generalisation.
                train_f = [i for i in range(ng) if i != mid_g] or [mid_g]
                U_pair = np.repeat(U_s[train_f], len(Y_q), axis=0)
                Y_pair = np.tile(Y_q, (len(train_f), 1))
                S_pair = S_t[train_f].reshape(-1, 2)
                dn = ml_models.DeepONet(
                    n_sensors=U_s.shape[1],
                    trunk_in=2,
                    hidden=int(mparams.get("hidden", 64)),
                    out_dim=2,
                    lr=float(mparams.get("lr", 0.002)),
                    device=device,
                    n_fourier=16,
                    sigma=2.0,
                    sensor_components=2,
                )
                dn.fit(
                    U_pair,
                    Y_pair,
                    S_pair,
                    epochs=int(mparams.get("epochs", 30)),
                    batch_size=max(256, int(mparams.get("batch_size", 4096))),
                    callback=_cb,
                )
                U_pred = np.repeat(U_s[mid_g : mid_g + 1], len(Y_q), axis=0)
                pr = dn.predict(U_pred, Y_q)
                pred_mag = np.hypot(pr[:, 0].reshape(hg, wg), pr[:, 1].reshape(hg, wg))
                actual_mag = np.hypot(u_g[mid_g], v_g[mid_g])
                model_obj = dn
                compare_note = f" (held-out frame, {len(idx)} sensors)"
            else:
                raise ValueError(f"Unknown ML model key: {model_key!r}")

            out_png = self._next_png(f"ml_{model_key}")
            plots.render_ml_comparison(out_png, actual_mag, pred_mag, model_key.upper())
            rmse = float(np.sqrt(np.mean((actual_mag - pred_mag) ** 2)))
            # Context: error of simply predicting the time-mean |V| field.
            mean_mag = np.mean(np.hypot(u_g, v_g), axis=0)
            if mean_mag.shape == actual_mag.shape:
                base = float(np.sqrt(np.mean((actual_mag - mean_mag) ** 2)))
                extra_metrics["mean_field_rmse"] = base
                extra_note = f"{compare_note} · mean-field baseline {base:.4g} m/s{extra_note}"
            else:
                extra_note = f"{compare_note}{extra_note}"
            self.last_ml_model = model_obj
            self.last_ml_key = model_key
            self.last_ml_grid_shape = [int(hg), int(wg)]
            self.last_ml_train_stats = reliability.flow_input_stats(
                u_g, v_g, float(self.meters_per_pixel), float(self.of_result.get("FPS", 30.0))
            )
            return {
                "model_key": model_key,
                "metrics": {"rmse": rmse, "final_loss": losses[-1] if losses else 0.0, **extra_metrics},
                "loss_history": losses,
                "plot_png": out_png,
                "summary": f"{model_key.upper()} complete{grid_note} · RMSE={rmse:.4g} m/s{extra_note}",
            }

        return self._run_job("ml", _work, as_async)

    def rpc_export_ml_model(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.last_ml_model is None:
            raise RuntimeError("No trained PyTorch model available to export.")
        path = str(params.get("path", ""))
        formats = params.get("formats", ["pt"])
        meta = {
            "model_key": self.last_ml_key,
            "grid_shape": self.last_ml_grid_shape,
            "meters_per_pixel": float(self.meters_per_pixel),
            "fps": float(self.of_result.get("FPS", 30.0)) if self.of_result else None,
            "train_stats": self.last_ml_train_stats,
        }
        written = ml_models.export_model(self.last_ml_model, path, formats=formats, metadata=meta)
        return {"written": written}

    # ------------------------------------------------------------------
    #  Trained-Model Inference (load exported .pt or use last trained)
    # ------------------------------------------------------------------
    def rpc_load_ml_model(self, params: dict[str, Any]) -> dict[str, Any]:
        path = str(params.get("path", "")).strip()
        device = "cuda" if ml_models.gpu_available() else "cpu"
        model, info = ml_models.load_exported_model(path, device=device)
        self.loaded_ml_model = model
        self.loaded_ml_info = info
        self.last_inference_field = None
        self.history.log("load_ml_model", {"path": path}, notes=info.get("model_class", ""))
        return dict(info)

    def rpc_use_last_ml_model(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.last_ml_model is None:
            raise RuntimeError("No trained neural surrogate in this session yet. Train one on the ML Models tab or load a .pt file.")
        cls_name = type(self.last_ml_model).__name__
        mkey = self.last_ml_key or cls_name.lower()
        info = {
            "model_class": cls_name,
            "model_key": mkey,
            "config": ml_models._model_config(self.last_ml_model),
            "metadata": {
                "model_key": mkey,
                "grid_shape": self.last_ml_grid_shape,
                "train_stats": self.last_ml_train_stats,
            },
            "grid_shape": self.last_ml_grid_shape,
            "requires_flow": mkey not in ("pinn", "gan"),
            "path": "",
            "filename": f"In-session {cls_name}",
        }
        self.loaded_ml_model = self.last_ml_model
        self.loaded_ml_info = info
        self.last_inference_field = None
        return dict(info)

    def rpc_run_ml_inference(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.loaded_ml_model is None:
            raise RuntimeError("Load a trained .pt model (or click 'Use last trained model') first.")
        as_async = bool(params.get("async", False))
        frame_idx = int(params.get("frame_idx", 0))
        time_frac = float(params.get("time_frac", 0.5))
        n_steps = max(1, int(params.get("n_steps", 1)))

        def _work() -> dict[str, Any]:
            model = self.loaded_ml_model
            info = self.loaded_ml_info
            mkey = str(info.get("model_key", "")).lower()
            cls_name = str(info.get("model_class", type(model).__name__))
            saved_grid = info.get("grid_shape")
            has_flow = self.of_result is not None and bool(self.mmap_paths)

            if has_flow:
                u_mm, v_mm, _ = self._open_mmaps()
                n, h0, w0 = u_mm.shape
                f_idx = max(0, min(frame_idx, n - 1))
                if saved_grid and len(saved_grid) == 2:
                    gh, gw = int(saved_grid[0]), int(saved_grid[1])
                else:
                    scale = min(1.0, 64.0 / float(max(h0, w0, 1)))
                    gh, gw = max(4, int(round(h0 * scale))), max(4, int(round(w0 * scale)))

                def _resize_frame(idx: int) -> tuple[np.ndarray, np.ndarray]:
                    uf = np.asarray(u_mm[idx], dtype=np.float32)
                    vf = np.asarray(v_mm[idx], dtype=np.float32)
                    if gh != h0 or gw != w0:
                        uf = cv2.resize(uf, (gw, gh), interpolation=cv2.INTER_AREA)
                        vf = cv2.resize(vf, (gw, gh), interpolation=cv2.INTER_AREA)
                    return uf, vf

                u_act, v_act = _resize_frame(f_idx)
                actual_mag: Optional[np.ndarray] = np.hypot(u_act, v_act)
            else:
                if mkey not in ("pinn", "gan"):
                    raise RuntimeError(
                        f"{cls_name} needs an optical-flow velocity field as input. "
                        "Open a video and run Optical Flow on the Setup tab first."
                    )
                n, f_idx = 1, 0
                if saved_grid and len(saved_grid) == 2:
                    gh, gw = int(saved_grid[0]), int(saved_grid[1])
                else:
                    gh, gw = 48, 64
                u_act = v_act = None
                actual_mag = None

            t_val = (float(f_idx) / max(n, 1)) if has_flow else float(np.clip(time_frac, 0.0, 1.0))

            if mkey == "pinn":
                import torch

                yy, xx = np.mgrid[0:gh, 0:gw]
                dev = model.device
                qx = torch.tensor(((xx + 0.5) / max(gw, 1)).reshape(-1, 1), dtype=torch.float32, device=dev)
                qy = torch.tensor(((yy + 0.5) / max(gh, 1)).reshape(-1, 1), dtype=torch.float32, device=dev)
                qt = torch.full((gh * gw, 1), t_val, dtype=torch.float32, device=dev)
                pu, pv, _ = model.predict(qx, qy, qt)
                pred_u = pu.reshape(gh, gw)
                pred_v = pv.reshape(gh, gw)
            elif mkey == "gan":
                dim = int(getattr(model, "data_dim", 2 * gh * gw) or (2 * gh * gw))
                if 2 * gh * gw != dim:
                    # Infer balanced aspect if grid_shape wasn't in checkpoint metadata
                    gh = max(2, int(round(np.sqrt(dim / 2.0))))
                    gw = max(2, (dim // 2) // gh)
                samp = model.sample(1)[0][: 2 * gh * gw].reshape(2, gh, gw)
                pred_u, pred_v = samp[0], samp[1]
                if actual_mag is not None and actual_mag.shape != (gh, gw):
                    actual_mag = cv2.resize(actual_mag, (gw, gh), interpolation=cv2.INTER_AREA)
            elif mkey == "vae":
                dim = int(getattr(model, "_dim", 2 * gh * gw) or (2 * gh * gw))
                if 2 * gh * gw != dim:
                    raise RuntimeError(
                        f"FlowVAE checkpoint expects {dim} features ({gh}×{gw}×2 = {2*gh*gw})."
                    )
                snap = np.stack([u_act, v_act], axis=0).reshape(1, -1)
                rec = model.reconstruct(snap)[0].reshape(2, gh, gw)
                pred_u, pred_v = rec[0], rec[1]
            elif mkey == "ae_sindy":
                dim = int(getattr(model, "_dim", 2 * gh * gw) or (2 * gh * gw))
                if 2 * gh * gw != dim:
                    raise RuntimeError(
                        f"Autoencoder-SINDy checkpoint expects {dim} features ({gh}×{gw}×2 = {2*gh*gw})."
                    )
                x0 = np.stack([u_act, v_act], axis=-1).astype(np.float32)
                steps = max(2, n_steps + 1)
                traj = model.predict_trajectory(steps, x0=x0)
                rec = traj[-1].reshape(gh, gw, 2)
                pred_u, pred_v = rec[..., 0], rec[..., 1]
                stride_m = max(1, int(getattr(model, "frame_stride", 1)))
                target_idx = min(n - 1, f_idx + n_steps * stride_m)
                u_t, v_t = _resize_frame(target_idx)
                actual_mag = np.hypot(u_t, v_t)
            elif mkey == "fno":
                # The FNO learned one step of ``frame_stride`` frames.
                stride_m = max(1, int(getattr(model, "frame_stride", 1)))
                src_idx = max(0, f_idx - stride_m)
                u_in, v_in = _resize_frame(src_idx)
                inp = np.stack([u_in, v_in], axis=0)[None, ...]
                pr = model.predict(inp)[0]
                pred_u, pred_v = pr[0], pr[1]
            elif mkey == "convlstm":
                stride_m = max(1, int(getattr(model, "frame_stride", 1)))
                hist = [f_idx - k * stride_m for k in range(3, -1, -1) if f_idx - k * stride_m >= 0]
                frames = [np.stack(_resize_frame(i), axis=-1) for i in hist]
                seq_in = np.stack(frames, axis=0).astype(np.float32)
                pr = model.predict(seq_in, n_steps=n_steps)[-1]
                pred_u, pred_v = pr[..., 0], pr[..., 1]
                target_idx = min(n - 1, f_idx + n_steps * stride_m)
                u_t, v_t = _resize_frame(target_idx)
                actual_mag = np.hypot(u_t, v_t)
            elif mkey == "deeponet":
                n_sens = int(getattr(model, "n_sensors", 32))
                comps = int(getattr(model, "sensor_components", 1))
                if comps == 2:
                    idx = _deeponet_sensor_idx(gh, gw, n_sens // 2)
                    u_s = np.concatenate(
                        [u_act.reshape(1, -1)[:, idx], v_act.reshape(1, -1)[:, idx]], axis=1
                    ).astype(np.float32)
                else:  # checkpoints from before (u-only sensors)
                    idx = np.linspace(0, gh * gw - 1, min(n_sens, gh * gw), dtype=int)
                    u_s = u_act.reshape(1, -1)[:, idx].astype(np.float32)
                yy, xx = np.mgrid[0:gh, 0:gw]
                y_q = np.stack([(xx / max(gw, 1)).ravel(), (yy / max(gh, 1)).ravel()], axis=-1).astype(np.float32)
                u_rep = np.repeat(u_s, len(y_q), axis=0)
                pr = model.predict(u_rep, y_q)
                pred_u = pr[:, 0].reshape(gh, gw)
                pred_v = pr[:, 1].reshape(gh, gw)
            else:
                raise ValueError(f"Unsupported inference model key: {mkey!r}")

            # Out-of-distribution check of the network's input field.
            ood_res: Optional[dict[str, Any]] = None
            train_stats = (info.get("metadata") or {}).get("train_stats")
            if train_stats and has_flow and u_act is not None and mkey not in ("pinn", "gan"):
                shift = reliability.input_shift(
                    train_stats,
                    u_act,
                    v_act,
                    float(self.meters_per_pixel),
                    float(self.of_result.get("FPS", 30.0)),
                )
                ood_png = self._next_png(f"infer_ood_{mkey}")
                plots.render_input_shift(ood_png, train_stats, shift, cls_name)
                ood_res = {k: val for k, val in shift.items() if k not in ("outside_mask", "input_mag")}
                ood_res["plot_png"] = ood_png
            elif has_flow and mkey not in ("pinn", "gan"):
                ood_res = {
                    "is_ood": None,
                    "verdict": "no training statistics in this checkpoint (exported before 3.0.2); retrain to enable the OOD check",
                }

            pred_mag = np.hypot(pred_u, pred_v)
            mean_v = float(np.nanmean(pred_mag))
            max_v = float(np.nanmax(pred_mag))
            out_png = self._next_png(f"infer_{mkey}")
            rmse: Optional[float] = None
            mae: Optional[float] = None
            legend: Optional[dict[str, Any]] = None
            if actual_mag is not None:
                plots.render_ml_comparison(out_png, actual_mag, pred_mag, f"{cls_name} inference")
                diff = actual_mag - pred_mag
                rmse = float(np.sqrt(np.nanmean(diff**2)))
                mae = float(np.nanmean(np.abs(diff)))
                summary = (
                    f"{cls_name} inference ({gw}×{gh}, frame {f_idx + 1}): "
                    f"RMSE={rmse:.4g} m/s · MAE={mae:.4g} m/s · Mean |V|={mean_v:.4g} m/s"
                )
            else:
                res_plot = plots.render_scalar_field(
                    out_png,
                    pred_mag,
                    f"{cls_name} predicted |V| (t={time_frac:.2f})",
                    "m/s",
                    float(self.meters_per_pixel),
                    cmap="turbo",
                    legend_mode=2,
                    contour_lines=False,
                )
                legend = res_plot.get("legend")
                summary = (
                    f"{cls_name} standalone inference ({gw}×{gh}, t={time_frac:.2f}): "
                    f"Mean |V|={mean_v:.4g} m/s · Max |V|={max_v:.4g} m/s"
                )

            self.last_inference_field = {
                "u": np.asarray(pred_u, dtype=np.float32),
                "v": np.asarray(pred_v, dtype=np.float32),
                "mag": np.asarray(pred_mag, dtype=np.float32),
                "model_class": cls_name,
                "model_key": mkey,
                "grid_shape": [int(gh), int(gw)],
                "frame_idx": int(f_idx),
                "time_frac": float(t_val),
                "plot_png": out_png,
            }

            return {
                "model_class": cls_name,
                "model_key": mkey,
                "grid_shape": [gh, gw],
                "mean_speed": mean_v,
                "max_speed": max_v,
                "rmse": rmse,
                "mae": mae,
                "plot_png": out_png,
                "legend": legend,
                "summary": summary + (f" · input {ood_res['verdict']}" if ood_res and ood_res.get("is_ood") is not None else ""),
                "ood": ood_res,
            }

        return self._run_job("inference", _work, as_async)

    def rpc_export_inference_field(self, params: dict[str, Any]) -> dict[str, Any]:
        if self.last_inference_field is None:
            raise RuntimeError("No inferred velocity field available. Run surrogate inference first.")
        path = str(params.get("path", "")).strip()
        if not path:
            raise ValueError("Export path is required.")
        kind = str(params.get("kind", "")).strip().lower()
        if not kind:
            lp = path.lower()
            if lp.endswith(".csv"):
                kind = "csv"
            elif lp.endswith(".png"):
                kind = "png"
            else:
                kind = "npz"

        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        fld = self.last_inference_field
        u = np.asarray(fld["u"], dtype=np.float32)
        v = np.asarray(fld["v"], dtype=np.float32)
        mag = np.asarray(fld["mag"], dtype=np.float32)
        cls_name = str(fld.get("model_class", "Surrogate"))
        mkey = str(fld.get("model_key", ""))
        grid_shape = list(fld.get("grid_shape", [int(u.shape[0]), int(u.shape[1])]))
        f_idx = int(fld.get("frame_idx", 0))
        t_val = float(fld.get("time_frac", 0.0))

        if kind == "npz":
            if not path.lower().endswith(".npz"):
                path = path + ".npz"
            np.savez(
                path,
                u=u,
                v=v,
                mag=mag,
                grid_shape=np.asarray(grid_shape, dtype=np.int32),
                frame_idx=np.int32(f_idx),
                time_frac=np.float32(t_val),
                model_class=cls_name,
                model_key=mkey,
            )
        elif kind == "csv":
            gh, gw = u.shape
            yy, xx = np.mgrid[0:gh, 0:gw]
            data = np.column_stack([xx.ravel(), yy.ravel(), u.ravel(), v.ravel(), mag.ravel()])
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("x,y,u,v,speed\n")
                np.savetxt(f, data, fmt=["%d", "%d", "%.6g", "%.6g", "%.6g"], delimiter=",")
        elif kind == "png":
            src_png = str(fld.get("plot_png", ""))
            if src_png and os.path.isfile(src_png):
                shutil.copyfile(src_png, path)
            else:
                plots.render_scalar_field(
                    path,
                    mag,
                    f"{cls_name} predicted |V|",
                    "m/s",
                    float(self.meters_per_pixel),
                    cmap="turbo",
                    legend_mode=2,
                    contour_lines=False,
                )
        else:
            raise ValueError(f"Unsupported inference export kind: {kind!r} (expected 'npz', 'csv', or 'png').")

        note = f"Exported inferred field ({kind.upper()}) to {path}"
        self.history.log("export_inference_field", {"kind": kind, "path": path}, notes=note)
        return {
            "kind": kind,
            "path": path,
            "grid_shape": grid_shape,
            "model_class": cls_name,
            "message": note,
        }

    # ------------------------------------------------------------------
    #  Export
    # ------------------------------------------------------------------
    def _build_meta(self) -> dict[str, Any]:
        proj = {
            "video_file": self.video_file,
            "roi_box": self.roi_box or [],
            "calibration_px": self.calib_px,
            "calibration_m": self.calib_m,
            "meters_per_pixel": self.meters_per_pixel,
            "optical_flow": self.flow_cfg,
            "sindy": self.sindy_cfg,
        }
        extra = None
        if self.last_reliability:
            extra = {
                "reliability": {
                    k: val for k, val in self.last_reliability.items() if not k.endswith("_png")
                }
            }
        return export.build_metadata(proj, self.of_result or {}, self.sindy_result or {}, extra=extra)

    def rpc_export_data(self, params: dict[str, Any]) -> dict[str, Any]:
        kind = str(params.get("kind", "csv"))
        path = str(params.get("path", "")).strip()
        as_async = bool(params.get("async", False))
        if not path:
            raise ValueError("Export path is required.")

        def _work() -> dict[str, Any]:
            u_mm, v_mm, fr_mm = self._open_mmaps()
            pred = self.pred if self.pred is not None else np.zeros((*u_mm.shape, 2), dtype=np.float32)

            def _prog(cur: int, tot: int, stage: str) -> None:
                if self._cancel_event.is_set():
                    raise RuntimeError("Export cancelled.")
                self._send_event(
                    {
                        "event": "progress",
                        "job": "export",
                        "current": cur,
                        "total": tot,
                        "fraction": cur / max(tot, 1),
                        "stage": stage,
                    }
                )

            if kind == "csv":
                count = export.export_csv(path, u_mm, v_mm, pred, progress_cb=_prog)
                note = f"Exported {count} CSV files to {path}"
            elif kind == "hdf5":
                export.export_hdf5(path, u_mm, v_mm, fr_mm, pred, metadata=self._build_meta())
                note = f"Exported HDF5 to {path}"
            elif kind == "netcdf":
                export.export_netcdf(path, u_mm, v_mm, pred, metadata=self._build_meta())
                note = f"Exported NetCDF to {path}"
            elif kind == "parquet":
                export.export_parquet(path, u_mm, v_mm, pred, progress_cb=_prog)
                note = f"Exported Parquet to {path}"
            elif kind == "metadata":
                export.export_metadata(path, self._build_meta())
                note = f"Exported JSON metadata to {path}"
            elif kind == "pdf":
                export.export_pdf_report(
                    path,
                    u_mm,
                    v_mm,
                    pred,
                    metadata=self._build_meta(),
                    reliability=self.last_reliability,
                    has_prediction=self.pred is not None,
                )
                note = f"Exported PDF report to {path}"
            elif kind == "images":
                ext = str(params.get("ext", "png"))
                count = export.export_image_sequence(path, fr_mm, ext=ext, progress_cb=_prog)
                note = f"Exported {count} {ext.upper()} frames to {path}"
            elif kind == "animation":
                settings = self.rpc_get_settings({})
                ffmpeg_path = settings.get("ffmpeg_path") or None
                anim_path = export.export_animation(
                    path,
                    u_mm,
                    v_mm,
                    fr_mm,
                    pred,
                    self.meters_per_pixel,
                    fps=int(params.get("fps", 8)),
                    ffmpeg_path=ffmpeg_path,
                    progress_cb=_prog,
                )
                note = f"Exported {'GIF' if anim_path.lower().endswith('.gif') else 'MP4'} animation to {anim_path}"
            else:
                raise ValueError(f"Unknown export kind: {kind!r}")

            out = anim_path if kind == "animation" else path
            self.history.log("export", {"kind": kind, "path": out}, notes=note)
            return {"kind": kind, "path": out, "message": note}

        return self._run_job("export", _work, as_async)

    # ------------------------------------------------------------------
    #  Presets & Projects
    # ------------------------------------------------------------------
    @staticmethod
    def _usable_presets() -> list[str]:
        """Preset names; the Android app leaves out those whose flow backend is not in the APK."""
        names = project.list_presets()
        if os.environ.get("TR_ANDROID") != "1":
            return names
        backends = optical_flow.available_backends()
        return [
            n
            for n in names
            if project.load_preset(n).optical_flow.get("backend", "farneback") in backends
        ]

    def rpc_list_presets(self, params: dict[str, Any]) -> dict[str, Any]:
        names = self._usable_presets()
        items = []
        for nm in names:
            try:
                p = project.load_preset(nm)
                items.append(p.to_dict())
            except Exception:
                pass
        return {"presets": items}

    def rpc_load_preset(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name", ""))
        p = project.load_preset(name)
        self.flow_cfg.update(p.optical_flow or {})
        self.sindy_cfg.update(p.sindy or {})
        return p.to_dict()

    def rpc_save_preset(self, params: dict[str, Any]) -> dict[str, Any]:
        name = str(params.get("name", "")).strip()
        if not name:
            raise ValueError("Preset name is required.")
        p = project.Preset(
            name=name,
            description=str(params.get("description", "")),
            optical_flow=dict(params.get("optical_flow", self.flow_cfg)),
            sindy=dict(params.get("sindy", self.sindy_cfg)),
        )
        path = project.save_preset(p)
        return {"path": path, "preset": p.to_dict()}

    def rpc_save_project(self, params: dict[str, Any]) -> dict[str, Any]:
        path = str(params.get("path", "")).strip()
        if not path:
            raise ValueError("Project path is required.")
        state = {
            "video_file": self.video_file,
            "roi_box": self.roi_box,
            "calib_px": self.calib_px,
            "calib_m": self.calib_m,
            "meters_per_pixel": self.meters_per_pixel,
            "optical_flow": self.flow_cfg,
            "sindy": self.sindy_cfg,
            "of_result": self.of_result,
            "history": self.history.to_list(),
        }
        out = project.save_project(
            path,
            state,
            mmap_paths=self.mmap_paths or None,
            bundle_mmaps=bool(params.get("bundle_mmaps", True)),
        )
        return {"path": out}

    def rpc_load_project(self, params: dict[str, Any]) -> dict[str, Any]:
        path = str(params.get("path", "")).strip()
        state = project.load_project(path)
        self.video_file = state.get("video_file")
        self.video_info = {}
        self.roi_box = state.get("roi_box")
        self.calib_px = float(state.get("calib_px", 100.0))
        self.calib_m = float(state.get("calib_m", 0.1))
        self.meters_per_pixel = float(state.get("meters_per_pixel", 0.001))
        self.flow_cfg.update(state.get("optical_flow") or {})
        self.sindy_cfg.update(state.get("sindy") or {})
        # Clear stale downstream artifacts from any prior session
        self.sindy_result = None
        self.sindy_model = None
        self.X_data = None
        self.Xdot_data = None
        self.pred = None
        self.last_errors = None
        self.last_reliability = None
        self.last_ml_model = None
        self.last_ml_key = None
        self.last_inference_field = None

        self.of_result = state.get("of_result")
        bundled = state.get("bundled_mmaps") or {}
        if bundled and all(os.path.exists(p) for p in bundled.values()):
            self.mmap_paths = bundled
        else:
            self.mmap_paths = {}
            self.of_result = None

        if self.video_file and os.path.exists(self.video_file):
            cap = videoprobe.open_capture(self.video_file)
            if cap.isOpened():
                vp = videoprobe.probe(self.video_file, cap)
                width, height = vp["width"], vp["height"]
                fps = float(vp["fps"])
                frame_count = int(vp["frame_count"])
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    png_path = self._next_png("video_first_frame")
                    cv2.imwrite(png_path, frame)
                    self.video_info = {
                        "path": self.video_file,
                        "filename": os.path.basename(self.video_file),
                        "width": width,
                        "height": height,
                        "fps": fps,
                        "frame_count": frame_count,
                        "first_frame_png": png_path,
                        "default_roi": [0, 0, width, height],
                    }
            else:
                cap.release()

        if state.get("history"):
            self.history = project.ProcessingHistory.from_list(state["history"])
        else:
            self.history = project.ProcessingHistory()
        return self.rpc_get_session_state({})

    def rpc_load_wake_handoff(self, params: dict[str, Any]) -> dict[str, Any]:
        path = str(params.get("path", "")).strip()
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Wake handoff file not found: {path!r}")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Invalid .trwake.json format: expected JSON object.")

        raw_video = str(
            data.get("video_path") or data.get("video_file") or data.get("video") or ""
        ).strip()
        if not raw_video:
            raise ValueError("Wake handoff JSON is missing 'video_path'.")
        if not os.path.isabs(raw_video):
            cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), raw_video))
            if os.path.exists(cand):
                raw_video = cand

        vinfo = self.rpc_open_video({"path": raw_video})

        cal_params: dict[str, Any] = {}
        roi = data.get("roi_box") or data.get("wake_roi") or data.get("roi")
        if isinstance(roi, (list, tuple)) and len(roi) == 4:
            cal_params["roi_box"] = [int(round(float(v))) for v in roi]
        if "calib_px" in data and "calib_m" in data:
            cal_params["calib_px"] = float(data["calib_px"])
            cal_params["calib_m"] = float(data["calib_m"])
        elif "meters_per_pixel" in data:
            mpp_in = max(float(data["meters_per_pixel"]), 1e-9)
            cal_params["calib_px"] = 100.0
            cal_params["calib_m"] = 100.0 * mpp_in
        elif "pixels_per_meter" in data:
            ppm = max(float(data["pixels_per_meter"]), 1e-6)
            cal_params["calib_px"] = ppm
            cal_params["calib_m"] = 1.0

        cal = self.rpc_set_roi_calibration(cal_params)
        self.history.log(
            "load_wake_handoff",
            {"path": path, "video": raw_video, "roi_box": cal["roi_box"]},
            notes=f"Wake handoff from {data.get('source', 'Gathi Track')}",
        )
        return {
            "handoff_path": path,
            "source": str(data.get("source", "Gathi Track")),
            "video_info": vinfo,
            "calibration": cal,
            "metadata": data.get("metadata", {}),
            "recent": project.load_recent(),
        }
