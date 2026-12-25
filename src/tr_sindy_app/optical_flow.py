"""Optical-flow computation backends and helpers.

Backends:
    * Farneback (dense, OpenCV)            - the original default
    * Lucas-Kanade (sparse feature track) - upsampled to a dense grid
    * TV-L1 (DualTVL1, OpenCV optflow)    - total-variation regularised
    * RAFT / PWC-Net (torchvision)        - deep learning, lazy import

Additional capabilities:
    * Temporal smoothing (exponential / moving-average) of the flow field
    * Multi-scale pyramid processing (coarse-to-fine)
    * Forward-backward consistency error & per-pixel quality metrics
    * Outlier masking & interpolation (delegated to quality.py)

All backends return a flow array of shape (H, W, 2) in (x, y) pixel units.
"""

from __future__ import annotations

import gc
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from . import videoprobe
from ._logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------
#  Backend registry
# ---------------------------------------------------------------------
_AVAILABLE_BACKENDS: list[str] | None = None


def available_backends() -> list[str]:
    """Return the list of optical-flow backends usable in this environment.

    Uses ``importlib.util.find_spec`` to probe for torch/torchvision without
    actually importing them (importing torch takes ~10s on some systems).
    The result is cached after the first call.
    """
    global _AVAILABLE_BACKENDS
    if _AVAILABLE_BACKENDS is not None:
        return _AVAILABLE_BACKENDS
    import importlib.util

    backends = ["farneback", "lucas_kanade", "tvl1"]
    if importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"):
        backends.append("raft")
        # PWC-Net: not probed here because find_spec on the submodule still
        # triggers a torch import (~4s).  The backend will raise a clear
        # error at runtime if selected and unavailable.
    _AVAILABLE_BACKENDS = backends
    return backends


def has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------
#  Single-pair flow estimators
# ---------------------------------------------------------------------
def farneback(prev_gray, curr_gray, params: Optional[dict] = None) -> np.ndarray:
    a = np.ascontiguousarray(prev_gray, dtype=np.uint8)
    b = np.ascontiguousarray(curr_gray, dtype=np.uint8)
    h, w = a.shape[:2]
    min_dim = max(min(h, w), 1)
    if os.environ.get("TR_ANDROID") == "1":
        # Safe pyramid levels & window size for OpenCV 4.5 arm64 NEON kernels.
        safe_levels = max(1, min(3, int(math.log2(max(min_dim, 32) / 16.0))))
        safe_win = max(5, min(15, (min_dim // 4) | 1))
        p = dict(
            pyr_scale=0.5,
            levels=safe_levels,
            winsize=safe_win,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
    else:
        safe_levels = max(1, min(7, int(math.log(max(min_dim, 16) / 8.0) / math.log(1.0 / 0.3))))
        p = dict(pyr_scale=0.3, levels=safe_levels, winsize=21, iterations=7, poly_n=7, poly_sigma=1.1, flags=0)
    if params:
        p.update(params)
    return cv2.calcOpticalFlowFarneback(a, b, None, **p)


def lucas_kanade(
    prev_gray, curr_gray, params: Optional[dict] = None, grid_step: int = 8
) -> np.ndarray:
    """Sparse Lucas-Kanade feature tracking interpolated onto a dense grid."""
    p = dict(
        winSize=(21, 21),
        maxLevel=5,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if params:
        p.update(params)
    h, w = prev_gray.shape[:2]
    step = max(2, int(grid_step))
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    pts0 = np.ascontiguousarray(
        np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
    )
    pts1, st, _err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None, **p)
    if pts1 is None:
        return np.zeros((h, w, 2), np.float32)
    st = st.ravel().astype(bool) & np.isfinite(pts1).all(axis=1)
    src = pts0[st]
    dst = pts1[st] - pts0[st]
    if src.shape[0] < 4:
        return np.zeros((h, w, 2), np.float32)
    from scipy.interpolate import griddata

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    flow = np.zeros((h, w, 2), np.float32)
    for ch in (0, 1):
        vals = dst[:, ch].astype(np.float32)
        grid = griddata(src, vals, (gx, gy), method="linear")
        if grid is None or np.isnan(grid).any():
            nearest = griddata(src, vals, (gx, gy), method="nearest")
            if grid is None:
                grid = nearest
            else:
                nan_mask = np.isnan(grid)
                grid[nan_mask] = nearest[nan_mask]
        flow[..., ch] = grid.astype(np.float32)
    return flow


def tvl1(prev_gray, curr_gray, params: Optional[dict] = None) -> np.ndarray:
    """Dual TV-L1 optical flow (requires opencv-contrib)."""
    try:
        tvl1_ = cv2.optflow.DualTVL1OpticalFlow_create()
    except Exception as exc:
        raise RuntimeError(
            "TV-L1 optical flow requires opencv-contrib-python "
            "(cv2.optflow). Install it with: pip install opencv-contrib-python"
        ) from exc
    if params:
        for k, v in params.items():
            try:
                getattr(tvl1_, "set" + k[0].upper() + k[1:])(v)
            except Exception:
                pass
    return tvl1_.calc(prev_gray, curr_gray, None)


# ---------------------------------------------------------------------
#  Deep-learning backends (lazy torch import)
# ---------------------------------------------------------------------
@dataclass
class _DLCache:
    model: object = None
    name: str = ""
    device: str = "cpu"


_DL_CACHE = _DLCache()


def _load_dl_model(name: str):
    import torch
    from torchvision.models.optical_flow import raft_large, raft_small

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "raft":
        model = raft_large(weights="DEFAULT", progress=False).to(device).eval()
    elif name == "raft_small":
        model = raft_small(weights="DEFAULT", progress=False).to(device).eval()
    else:
        raise ValueError(f"Unknown DL flow backend: {name}")
    _DL_CACHE.model = model
    _DL_CACHE.name = name
    _DL_CACHE.device = device
    return model, device


def _raft_like(prev_gray, curr_gray, name: str = "raft") -> np.ndarray:
    """Run a torchvision RAFT-family model on a grayscale image pair.

    RAFT expects 3-channel images and dimensions divisible by 8. We pad
    with edge replication, replicate the grayscale to 3 channels, run
    inference, then crop the flow back to the original size.
    """
    import torch

    if _DL_CACHE.model is None or _DL_CACHE.name != name:
        _load_dl_model(name)
    model, device = _DL_CACHE.model, _DL_CACHE.device
    h, w = prev_gray.shape[:2]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    a = np.pad(prev_gray, ((0, pad_h), (0, pad_w)), mode="edge")
    b = np.pad(curr_gray, ((0, pad_h), (0, pad_w)), mode="edge")

    def _to_rgb_tensor(g):
        return torch.from_numpy(np.stack([g, g, g], 0)[None].astype(np.float32) / 255.0).to(device)

    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore")
        flow = model(_to_rgb_tensor(a), _to_rgb_tensor(b))[-1]
    # torchvision RAFT returns (B, 2, H_pad, W_pad) -> transpose to (H, W, 2)
    flow = flow[0].cpu().numpy().transpose(1, 2, 0)[:h, :w]
    return flow.astype(np.float32)


def raft(prev_gray, curr_gray, params: Optional[dict] = None) -> np.ndarray:
    return _raft_like(prev_gray, curr_gray, "raft")


def pwcnet(prev_gray, curr_gray, params: Optional[dict] = None) -> np.ndarray:
    # PWC-Net availability varies; fall back to RAFT-small if missing.
    try:
        from torchvision.models.optical_flow import pwcrnet  # noqa: F401
    except Exception:
        return _raft_like(prev_gray, curr_gray, "raft_small")
    return _raft_like(prev_gray, curr_gray, "pwcnet")


_BACKENDS: dict[str, Callable] = {
    "farneback": farneback,
    "lucas_kanade": lucas_kanade,
    "tvl1": tvl1,
    "raft": raft,
    "pwcnet": pwcnet,
}


def compute_pair(
    prev_gray, curr_gray, backend: str = "farneback", params: Optional[dict] = None
) -> np.ndarray:
    fn = _BACKENDS.get(backend)
    if fn is None:
        raise ValueError(
            f"Unknown optical-flow backend: {backend!r}. Available: {available_backends()}"
        )
    return fn(prev_gray, curr_gray, params)


# ---------------------------------------------------------------------
#  Multi-scale pyramid wrapper
# ---------------------------------------------------------------------
def compute_pair_multiscale(
    prev_gray, curr_gray, backend: str = "farneback", params: Optional[dict] = None, levels: int = 3
) -> np.ndarray:
    """Coarse-to-fine pyramid flow estimation.

    Computes flow at the coarsest level, warps the second image towards the
    first, then refines at the next finer level. Falls back to a single
    pass if the backend is already multi-scale (Farneback/RAFT).
    """
    if backend in ("farneback", "raft", "pwcnet") or levels <= 1:
        return compute_pair(prev_gray, curr_gray, backend, params)
    h, w = prev_gray.shape[:2]
    min_dim = min(h, w)
    if min_dim < 64 * (2 ** (levels - 1)):
        return compute_pair(prev_gray, curr_gray, backend, params)
    pyr_prev = [prev_gray]
    pyr_curr = [curr_gray]
    for _ in range(levels - 1):
        pyr_prev.append(cv2.pyrDown(pyr_prev[-1]))
        pyr_curr.append(cv2.pyrDown(pyr_curr[-1]))
    flow = compute_pair(pyr_prev[-1], pyr_curr[-1], backend, params)
    for lvl in range(levels - 2, -1, -1):
        h_l, w_l = pyr_prev[lvl].shape[:2]
        scale_x = w_l / float(flow.shape[1])
        scale_y = h_l / float(flow.shape[0])
        flow = cv2.resize(flow, (w_l, h_l), interpolation=cv2.INTER_CUBIC)
        flow[..., 0] *= scale_x
        flow[..., 1] *= scale_y
        warped = cv2.remap(
            pyr_curr[lvl],
            (np.arange(w_l, dtype=np.float32)[None, :] + flow[..., 0]).astype(np.float32),
            (np.arange(h_l, dtype=np.float32)[:, None] + flow[..., 1]).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        fine = compute_pair(pyr_prev[lvl], warped, backend, params)
        flow = flow + fine
    return flow


# ---------------------------------------------------------------------
#  Temporal smoothing
# ---------------------------------------------------------------------
def temporal_smooth(
    stack: np.ndarray, method: str = "ema", alpha: float = 0.6, window: int = 3
) -> np.ndarray:
    """Smooth a flow stack (T, H, W, 2) across the time axis.

    methods:
        ema    - exponential moving average (alpha = weight of new frame)
        moving - centered moving average over `window` frames
        none   - passthrough
    """
    if method == "none" or stack.shape[0] < 2:
        return stack
    out = np.empty_like(stack)
    if method == "ema":
        out[0] = stack[0]
        for i in range(1, stack.shape[0]):
            out[i] = alpha * stack[i] + (1 - alpha) * out[i - 1]
    elif method == "moving":
        k = max(1, window)
        for c in range(2):
            out[..., c] = _moving_avg(stack[..., c], k)
    else:
        raise ValueError(f"Unknown temporal smoothing method: {method}")
    return out


def _moving_avg(x: np.ndarray, k: int) -> np.ndarray:
    """Moving average along axis 0 with edge replication."""
    t = x.shape[0]
    out = np.empty_like(x)
    pad_left = k // 2
    pad_right = k - 1 - pad_left
    parts = []
    if pad_left > 0:
        parts.append(np.repeat(x[:1], pad_left, axis=0))
    parts.append(x)
    if pad_right > 0:
        parts.append(np.repeat(x[-1:], pad_right, axis=0))
    xp = np.concatenate(parts, axis=0)
    for i in range(t):
        out[i] = xp[i : i + k].mean(axis=0)
    return out


# ---------------------------------------------------------------------
#  Quality metrics
# ---------------------------------------------------------------------
def forward_backward_error(prev_gray, curr_gray, flow: np.ndarray) -> np.ndarray:
    """Per-pixel forward-backward consistency error.

    Computes flow from curr->prev and measures the endpoint mismatch.
    Returns an (H, W) array of endpoint errors in pixels.
    """
    a = np.ascontiguousarray(curr_gray, dtype=np.uint8)
    b = np.ascontiguousarray(prev_gray, dtype=np.uint8)
    h, w = flow.shape[:2]
    min_dim = max(min(h, w), 1)
    safe_levels = max(1, min(3 if os.environ.get("TR_ANDROID") == "1" else 5, int(math.log2(max(min_dim, 32) / 16.0))))
    safe_win = max(5, min(15, (min_dim // 4) | 1))
    fb = cv2.calcOpticalFlowFarneback(
        a,
        b,
        None,
        pyr_scale=0.5 if os.environ.get("TR_ANDROID") == "1" else 0.3,
        levels=safe_levels,
        winsize=safe_win,
        iterations=3,
        poly_n=5,
        poly_sigma=1.1,
        flags=0,
    )
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fwd = flow.astype(np.float32, copy=False)
    fwd_u = np.ascontiguousarray(fwd[..., 0], dtype=np.float32)
    fwd_v = np.ascontiguousarray(fwd[..., 1], dtype=np.float32)
    # Warp backward flow to the forward-displaced pixel (x + u_fwd, y + v_fwd)
    map_x = xs + fwd_u
    map_y = ys + fwd_v
    fb_warped = cv2.remap(
        fb.astype(np.float32, copy=False),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fb_u = np.ascontiguousarray(fb_warped[..., 0], dtype=np.float32)
    fb_v = np.ascontiguousarray(fb_warped[..., 1], dtype=np.float32)
    err = np.hypot(fwd_u + fb_u, fwd_v + fb_v)
    return err.astype(np.float32)


def flow_quality_metrics(prev_gray, curr_gray, flow: np.ndarray) -> dict:
    """Return a dict of scalar quality metrics for a flow field."""
    fb_err = forward_backward_error(prev_gray, curr_gray, flow)
    fu = np.ascontiguousarray(flow[..., 0], dtype=np.float32)
    fv = np.ascontiguousarray(flow[..., 1], dtype=np.float32)
    mag = np.hypot(fu, fv)
    return {
        "fb_mean": float(np.mean(fb_err)),
        "fb_median": float(np.median(fb_err)),
        "fb_p95": float(np.percentile(fb_err, 95)),
        "fb_max": float(np.max(fb_err)),
        "mag_mean": float(np.mean(mag)),
        "mag_std": float(np.std(mag)),
        "valid_fraction": float(np.mean(fb_err < 1.0)),
    }


# ---------------------------------------------------------------------
#  Full video processing
# ---------------------------------------------------------------------
@dataclass
class FlowConfig:
    backend: str = "farneback"
    backend_params: dict = field(default_factory=dict)
    multiscale: bool = False
    multiscale_levels: int = 3
    temporal_smoothing: str = "none"  # none|ema|moving
    temporal_alpha: float = 0.6
    temporal_window: int = 3
    enable_gauss: bool = False
    gauss_ksize: int = 5
    gauss_sigma: float = 1.3
    enable_nlm: bool = False
    nlm_h: float = 10.0
    nlm_template: int = 7
    nlm_search: int = 21
    compute_quality: bool = False


def _denoise(gray, cfg: FlowConfig):
    if cfg.enable_gauss:
        k = max(1, int(cfg.gauss_ksize) | 1)
        gray = cv2.GaussianBlur(gray, (k, k), float(cfg.gauss_sigma))
    if cfg.enable_nlm:
        tmpl = max(1, int(cfg.nlm_template) | 1)
        srch = max(tmpl, int(cfg.nlm_search) | 1)
        gray = cv2.fastNlMeansDenoising(
            gray,
            None,
            h=float(cfg.nlm_h),
            templateWindowSize=tmpl,
            searchWindowSize=srch,
        )
    return gray


def _safe_remove(path: str) -> None:
    """Remove a file, tolerating Windows file-locking of open memmaps."""
    try:
        os.remove(path)
    except Exception:
        pass


def _close_memmap(mm) -> None:
    """Flush and release a numpy memmap so the underlying file is unlocked.

    On Windows the OS keeps memory-mapped files locked until the mapping
    object is explicitly closed.  Simply letting the memmap go out of scope
    relies on garbage collection which may be delayed, causing subsequent
    ``os.remove`` / ``np.memmap(..., mode='w+')`` calls to fail with
    ``PermissionError``.  We flush, then del + gc to force immediate release.
    """
    if mm is None:
        return
    try:
        mm.flush()
    except Exception:
        pass
    try:
        underlying = getattr(mm, "_mmap", None)
        if underlying is not None:
            underlying.close()
    except Exception:
        pass
    gc.collect()


def _is_mediandk_green_eof(frame: np.ndarray) -> bool:
    """Detect Android MediaNDK's all-zero YUV EOF dummy frame (uniform green BGR=(0,135,0))."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return False
    b0, g0, r0 = int(frame[0, 0, 0]), int(frame[0, 0, 1]), int(frame[0, 0, 2])
    if b0 != 0 or r0 != 0 or not (120 <= g0 <= 165):
        return False
    return (
        int(frame[..., 0].max()) == 0
        and int(frame[..., 2].max()) == 0
        and int(frame[..., 1].min()) == int(frame[..., 1].max())
    )


def process_video(
    video_file: str,
    roi_box,
    meters_per_pixel: float,
    cfg: FlowConfig,
    mmap_paths: dict,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    preview_cb: Optional[Callable[[np.ndarray, int], None]] = None,
    known_total: Optional[int] = None,
    known_fps: Optional[float] = None,
) -> dict:
    """Run dense optical flow over a video ROI and stream results to memmaps.

    mmap_paths must contain 'u', 'v', 'frames' absolute .dat paths.
    Returns a metadata dict (also stored into mmap_paths by caller).
    """
    is_android = os.environ.get("TR_ANDROID") == "1"
    if is_android:
        try:
            cv2.setNumThreads(1)
        except Exception:
            pass
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass

    xa, ya, xb, yb = (int(v) for v in roi_box)
    roi_w, roi_h = xb - xa, yb - ya
    if roi_w <= 0 or roi_h <= 0:
        raise ValueError(f"Invalid ROI {roi_box}: width={roi_w}, height={roi_h}")

    # Probe BEFORE opening the streaming capture (or reuse known video_info)
    # so Android MediaCodec never opens two hardware decoders simultaneously.
    if known_total and known_total > 0 and known_fps and known_fps > 0:
        total = int(known_total)
        fps = float(known_fps)
    else:
        _vp = videoprobe.probe(video_file)
        total = int(_vp["frame_count"])
        fps = float(_vp["fps"])

    cap = videoprobe.open_capture(video_file)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_file}")

    ret, prev_full = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Could not read first frame from video.")
    fh, fw = prev_full.shape[:2]
    xa = max(0, min(xa, fw - 1))
    ya = max(0, min(ya, fh - 1))
    xb = max(xa + 1, min(xb, fw))
    yb = max(ya + 1, min(yb, fh))
    roi_w, roi_h = xb - xa, yb - ya

    # On Android, cap working resolution and frame count so HD/4K phone videos
    # stay within mobile RAM/disk budgets while preserving physical m/s units.
    scale = 1.0
    proc_w, proc_h = roi_w, roi_h
    frame_stride = 1
    if is_android:
        max_side = int(os.environ.get("TR_ANDROID_MAX_SIDE", "480"))
        if max(roi_w, roi_h) > max_side:
            scale = max_side / float(max(roi_w, roi_h))
            proc_w = max(16, int(round(roi_w * scale)))
            proc_h = max(16, int(round(roi_h * scale)))
        max_frames = int(os.environ.get("TR_ANDROID_MAX_FRAMES", "240"))
        if total > max_frames:
            frame_stride = max(1, int(math.ceil(total / float(max_frames))))

    eff_mpp = float(meters_per_pixel) / scale
    eff_fps = float(fps) / float(frame_stride)
    n_frames = max((total - 1) // frame_stride, 1)

    # Remove stale memmap files.  On Windows these may still be locked by
    # a previous run whose memmap objects have not yet been GC'd; the
    # _close_memmap helper (called at the end of every run) handles that.
    for key in ("u", "v", "frames"):
        _safe_remove(mmap_paths[key])

    u_mmap = np.memmap(mmap_paths["u"], dtype=np.float32, mode="w+", shape=(n_frames, proc_h, proc_w))
    v_mmap = np.memmap(mmap_paths["v"], dtype=np.float32, mode="w+", shape=(n_frames, proc_h, proc_w))
    frame_mmap = np.memmap(
        mmap_paths["frames"], dtype=np.uint8, mode="w+", shape=(n_frames, proc_h, proc_w)
    )

    def _prep_roi(full_frame: np.ndarray) -> np.ndarray:
        crop = full_frame[ya:yb, xa:xb]
        if proc_w != roi_w or proc_h != roi_h:
            crop = cv2.resize(crop, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        return _denoise(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cfg)

    prev_gray = _prep_roi(prev_full)

    quality_log = []
    raw_stack = []  # only kept if temporal smoothing requested
    do_smooth = cfg.temporal_smoothing != "none"
    frames_written = 0  # actual count (may be < n_frames if video ends early)

    if progress_cb:
        progress_cb(0, n_frames, "optical flow")

    try:
        for i in range(n_frames):
            frame = None
            for _skip in range(frame_stride):
                ret, f_cur = cap.read()
                if not ret or f_cur is None or _is_mediandk_green_eof(f_cur):
                    frame = None
                    break
                frame = f_cur
            if frame is None:
                break
            curr_gray = _prep_roi(frame)
            if cfg.multiscale:
                flow = compute_pair_multiscale(
                    prev_gray, curr_gray, cfg.backend, cfg.backend_params, cfg.multiscale_levels
                )
            else:
                flow = compute_pair(prev_gray, curr_gray, cfg.backend, cfg.backend_params)
            if do_smooth:
                raw_stack.append(flow.copy())
            else:
                fu, fv = cv2.split(flow)
                vel_scale = np.float32(eff_mpp * eff_fps)
                u_mmap[i] = fu * vel_scale
                v_mmap[i] = fv * vel_scale
            frame_mmap[i] = curr_gray

            # Quality metrics must use the *predecessor* frame, so compute
            # them BEFORE updating prev_gray.
            if cfg.compute_quality and (i % max(1, n_frames // 30) == 0):
                quality_log.append(flow_quality_metrics(prev_gray, curr_gray, flow))

            prev_gray = curr_gray.copy()
            frames_written = i + 1

            if preview_cb and (i % max(1, n_frames // 40) == 0 or i == n_frames - 1):
                preview_cb(_make_preview(curr_gray, flow), i)

            if progress_cb and (i % 3 == 0 or i == n_frames - 1):
                progress_cb(i + 1, n_frames, "optical flow")
    finally:
        cap.release()

    if do_smooth and raw_stack:
        stack = np.stack(raw_stack, axis=0)
        sm = temporal_smooth(stack, cfg.temporal_smoothing, cfg.temporal_alpha, cfg.temporal_window)
        vel_scale = np.float32(eff_mpp * eff_fps)
        for j in range(sm.shape[0]):
            fu_j, fv_j = cv2.split(sm[j])
            u_mmap[j] = fu_j * vel_scale
            v_mmap[j] = fv_j * vel_scale
        frames_written = sm.shape[0]

    u_mmap.flush()
    v_mmap.flush()
    frame_mmap.flush()
    _close_memmap(u_mmap)
    _close_memmap(v_mmap)
    _close_memmap(frame_mmap)

    if frames_written == 0:
        raise RuntimeError("Video must contain at least 2 frames for optical flow.")

    return {
        "frames": frames_written,
        "roi_h": proc_h,
        "roi_w": proc_w,
        "FPS": eff_fps,
        "meters_per_pixel": eff_mpp,
        "scale": scale,
        "frame_stride": frame_stride,
        "backend": cfg.backend,
        "multiscale": cfg.multiscale,
        "temporal_smoothing": cfg.temporal_smoothing,
        "quality_log": quality_log,
    }


def _make_preview(gray: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Compose an HSV + quiver preview frame (BGR) for live display."""
    rgb_disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    fu, fv = cv2.split(flow)
    mag, ang = cv2.cartToPolar(fu, fv)
    hsv = np.zeros_like(rgb_disp)
    hsv[..., 1] = 255
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    preview = cv2.addWeighted(rgb_disp, 0.5, bgr, 0.5, 0).astype(np.uint8)
    h, w = gray.shape[:2]
    grid_step = max(h // 25, 2)
    ygrid, xgrid = np.mgrid[0:h:grid_step, 0:w:grid_step]
    uf = fu[ygrid, xgrid]
    vf = fv[ygrid, xgrid]
    arrow_bgr = (15, 72, 217)  # daylight accent orange (#D9480F in BGR)
    for x, y, du, dv in zip(xgrid.ravel(), ygrid.ravel(), uf.ravel(), vf.ravel()):
        if not (np.isfinite(du) and np.isfinite(dv)):
            continue
        tx = int(round(max(-4096.0, min(4096.0, float(x) + float(du) * 2.0))))
        ty = int(round(max(-4096.0, min(4096.0, float(y) + float(dv) * 2.0))))
        cv2.arrowedLine(preview, (int(x), int(y)), (tx, ty), arrow_bgr, 1, tipLength=0.28)
    return preview
