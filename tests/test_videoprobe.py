"""Video properties when OpenCV's backend cannot report them (Android MediaNDK)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tr_sindy_app import videoprobe
from tr_sindy_app.bridge import SindySession

from test_bridge import _make_synthetic_video

_REAL_CAPTURE = cv2.VideoCapture


class _AndroidLikeCapture:
    """Decodes frames but reports 0 for every property and cannot seek,
    like OpenCV 4.5's Android MediaNDK backend."""

    def __init__(self, *a, **k):
        self._cap = _REAL_CAPTURE(*a, **k)

    def isOpened(self):
        return self._cap.isOpened()

    def read(self):
        return self._cap.read()

    def grab(self):
        return self._cap.grab()

    def release(self):
        self._cap.release()

    def get(self, prop):
        return 0.0

    def set(self, prop, value):
        return False


@pytest.fixture
def android_cv(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", _AndroidLikeCapture)


def test_container_info_matches_writer(tmp_path):
    path = _make_synthetic_video(str(tmp_path / "v.mp4"), n_frames=12)
    info = videoprobe.container_info(path)
    assert info == {"width": 64, "height": 48, "frame_count": 12, "fps": pytest.approx(15.0)}


def test_probe_without_backend_properties(tmp_path, android_cv):
    path = _make_synthetic_video(str(tmp_path / "v.mp4"), n_frames=12)
    p = videoprobe.probe(path)
    assert (p["width"], p["height"], p["frame_count"]) == (64, 48, 12)
    assert p["fps"] == pytest.approx(15.0)
    assert p["fps_guessed"] is False and p["seekable"] is False


def test_probe_counts_frames_when_container_unknown(tmp_path, android_cv):
    path = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (64, 48))
    for t in range(9):
        writer.write(np.full((48, 64, 3), t * 20, np.uint8))
    writer.release()
    p = videoprobe.probe(path)
    assert (p["width"], p["height"], p["frame_count"]) == (64, 48, 9)
    assert p["fps_guessed"] is True and p["fps"] == videoprobe.DEFAULT_FPS


def test_seek_by_reopening(tmp_path, android_cv):
    path = _make_synthetic_video(str(tmp_path / "v.mp4"), n_frames=12)
    ref = _REAL_CAPTURE(path)
    ref.set(cv2.CAP_PROP_POS_FRAMES, 7)
    _, want = ref.read()
    ref.release()
    cap = cv2.VideoCapture(path)
    cap = videoprobe.seek(cap, path, 7, seekable=False)
    _, got = cap.read()
    cap.release()
    assert (got == want).all()


def test_pipeline_on_android_like_backend(tmp_path, android_cv):
    path = _make_synthetic_video(str(tmp_path / "v.mp4"), n_frames=12)
    sess = SindySession(temp_dir=str(tmp_path / "sess"))
    try:
        v = sess.dispatch("open_video", {"path": path})
        assert (v["width"], v["height"], v["frame_count"]) == (64, 48, 12)
        assert v["fps"] == pytest.approx(15.0)
        sess.dispatch("set_roi_calibration", {"roi_box": [4, 4, 60, 44], "calib_px": 56.0, "calib_m": 0.1})
        of = sess.dispatch("run_optical_flow", {"backend": "farneback"})
        assert of["frames"] == 11
        assert of["fps"] == pytest.approx(15.0)
    finally:
        sess.close()


def test_streamed_error_metrics_match_exact():
    from tr_sindy_app import analysis

    rng = np.random.default_rng(3)
    u = rng.normal(0.1, 0.05, (12, 40, 30)).astype(np.float32)
    v = rng.normal(-0.2, 0.08, (12, 40, 30)).astype(np.float32)
    pred = np.stack([u + rng.normal(0, 0.01, u.shape), v * 0.9], axis=-1).astype(np.float32)
    exact = analysis.error_metrics(u, v, pred[..., 0], pred[..., 1])
    streamed = analysis.error_metrics_streamed(u, v, pred)
    for k, want in exact.items():
        assert streamed[k] == pytest.approx(want, rel=1e-6, abs=1e-9), k


def test_animation_export_falls_back_to_gif_without_ffmpeg(tmp_path, monkeypatch):
    """Android ships no FFmpeg binary: the animation export writes a GIF instead of failing."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.animation as animation
    import numpy as np

    from tr_sindy_app import export

    monkeypatch.setattr(animation.writers, "is_available", lambda name: False)
    u = np.random.default_rng(0).normal(size=(3, 20, 20)).astype(np.float32)
    v = np.zeros_like(u)
    frames = np.zeros((3, 20, 20), np.uint8)
    out = export.export_animation(str(tmp_path / "anim.mp4"), u, v, frames, np.stack([u, v], -1), 0.001, fps=4)
    assert out.endswith(".gif")
    assert (tmp_path / "anim.gif").stat().st_size > 0
