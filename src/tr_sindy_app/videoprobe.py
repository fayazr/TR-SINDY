"""Video properties that do not depend on the OpenCV backend.

OpenCV's Android backend (MediaNDK, as built for Android in OpenCV 4.5) decodes
frames but reports 0 for the frame count, width, height and fps, and cannot
seek.  These helpers fill the gaps: they read the numbers from the MP4/MOV
container itself (pure Python), fall back to counting frames, and seek by
reopening the file and skipping frames when the backend cannot seek.

On desktop OpenCV (FFmpeg backend) the backend's own values are used unchanged.
"""

from __future__ import annotations

import os
import struct
from typing import Any, Optional

import cv2
import numpy as np

DEFAULT_FPS = 30.0
_ANDROID_DECODER_CLASS = "com.turbulencerealm.sindy.AndroidVideoDecoder"
_MJPEG_API = getattr(cv2, "CAP_OPENCV_MJPEG", None)


# ----------------------------------------------------------------------------
#  MP4 / MOV container parsing
# ----------------------------------------------------------------------------
_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def _boxes(f, start: int, end: int):
    """Yield (type, payload_start, payload_end) for the boxes in [start, end)."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, btype = struct.unpack(">I4s", hdr)
        hlen = 8
        if size == 1:
            ext = f.read(8)
            if len(ext) < 8:
                return
            size = struct.unpack(">Q", ext)[0]
            hlen = 16
        elif size == 0:
            size = end - pos
        if size < hlen:
            return
        yield btype, pos + hlen, min(pos + size, end)
        pos += size


def _find(f, start: int, end: int, btype: bytes):
    for t, s, e in _boxes(f, start, end):
        if t == btype:
            return s, e
    return None


def _video_track(f, s: int, e: int) -> Optional[dict[str, Any]]:
    mdia = _find(f, s, e, b"mdia")
    if not mdia:
        return None
    hdlr = _find(f, *mdia, b"hdlr")
    if not hdlr:
        return None
    f.seek(hdlr[0] + 8)
    if f.read(4) != b"vide":
        return None
    mdhd = _find(f, *mdia, b"mdhd")
    if not mdhd:
        return None
    f.seek(mdhd[0])
    version = f.read(1)[0]
    if version == 1:
        f.seek(mdhd[0] + 4 + 16)
        timescale, duration = struct.unpack(">IQ", f.read(12))
    else:
        f.seek(mdhd[0] + 4 + 8)
        timescale, duration = struct.unpack(">II", f.read(8))
    minf = _find(f, *mdia, b"minf")
    stbl = _find(f, *minf, b"stbl") if minf else None
    if not stbl:
        return None
    info: dict[str, Any] = {"width": 0, "height": 0, "frame_count": 0, "fps": 0.0}
    stsz = _find(f, *stbl, b"stsz")
    if stsz:
        f.seek(stsz[0] + 8)
        info["frame_count"] = struct.unpack(">I", f.read(4))[0]
    stts = _find(f, *stbl, b"stts")
    total_delta = 0
    n_stts = 0
    if stts:
        f.seek(stts[0] + 4)
        entries = struct.unpack(">I", f.read(4))[0]
        for _ in range(min(entries, 1_000_000)):
            count, delta = struct.unpack(">II", f.read(8))
            n_stts += count
            total_delta += count * delta
    if not info["frame_count"]:
        info["frame_count"] = n_stts
    stsd = _find(f, *stbl, b"stsd")
    if stsd:
        # stsd: version/flags(4) entry_count(4); first entry: size(4) type(4)
        # reserved(6) dref(2) pre_defined/reserved(16) width(2) height(2)
        f.seek(stsd[0] + 8 + 8 + 8 + 16)
        info["width"], info["height"] = struct.unpack(">HH", f.read(4))
    span = total_delta or duration
    if timescale and span and info["frame_count"]:
        info["fps"] = info["frame_count"] * timescale / float(span)
    return info


def container_info(path: str) -> Optional[dict[str, Any]]:
    """Width, height, frame count and fps from an MP4/MOV file, or None."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            moov = _find(f, 0, size, b"moov")
            if not moov:
                return None
            for t, s, e in _boxes(f, *moov):
                if t == b"trak":
                    info = _video_track(f, s, e)
                    if info and info["frame_count"] > 0:
                        return info
    except (OSError, struct.error, IndexError, ValueError):
        return None
    return None


# ----------------------------------------------------------------------------
#  Android MediaCodec capture (avoids OpenCV 4.5 MediaNDK green-bar YUV bug)
# ----------------------------------------------------------------------------
def _load_android_decoder_cls():
    if os.environ.get("TR_ANDROID") != "1":
        return None
    try:
        from java import jclass  # type: ignore[import-not-found]

        return jclass(_ANDROID_DECODER_CLASS)
    except Exception:
        return None


class AndroidVideoCapture:
    """cv2.VideoCapture-compatible wrapper around Java MediaExtractor + MediaCodec.

    OpenCV 4.5's Android MediaNDK backend ignores MediaCodec stride, slice-height,
    and crop-rect metadata, producing neon green bars (zero-padded YUV rows) and
    shifted chroma planes on Android hardware decoders. Decoding via Android's
    Image API (YUV_420_888) and converting tightly packed I420 to BGR avoids
    this completely and adds proper rotation and seeking support.
    """

    def __init__(self, path: str, decoder_cls=None) -> None:
        self._path = str(path)
        self._decoder = None
        self._opened = False
        self._width = 0
        self._height = 0
        self._fps = 0.0
        self._frame_count = 0
        self._rotation = 0

        cls = decoder_cls if decoder_cls is not None else _load_android_decoder_cls()
        if cls is None:
            return
        try:
            dec = cls()
            if not dec.open(self._path):
                dec.release()
                return
            self._decoder = dec
            self._opened = True
            self._width = int(dec.getWidth() or 0)
            self._height = int(dec.getHeight() or 0)
            self._fps = float(dec.getFps() or 0.0)
            self._rotation = int(dec.getRotation() or 0) % 360

            ci = container_info(self._path) or {}
            if ci.get("frame_count", 0) > 0:
                self._frame_count = int(ci["frame_count"])
            if self._fps <= 0.0 and ci.get("fps", 0.0) > 0.0:
                self._fps = float(ci["fps"])
            if self._frame_count <= 0:
                dur_us = int(dec.getDurationUs() or 0)
                if dur_us > 0 and self._fps > 0.0:
                    self._frame_count = max(1, int(round((dur_us / 1_000_000.0) * self._fps)))
        except Exception:
            self.release()

    def isOpened(self) -> bool:
        return bool(self._opened and self._decoder is not None and self._decoder.isOpened())

    def read(self):
        if not self.isOpened():
            return False, None
        raw = self._decoder.readFrameI420()
        if raw is None:
            return False, None
        w = int(self._decoder.getDecodedWidth() or self._width)
        h = int(self._decoder.getDecodedHeight() or self._height)
        if w <= 0 or h <= 0:
            return False, None
        self._width = w
        self._height = h
        buf = bytes(raw)
        expected = w * h * 3 // 2
        if len(buf) < expected:
            return False, None
        yuv = np.frombuffer(buf, dtype=np.uint8, count=expected).reshape((h * 3 // 2, w))
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        if self._rotation == 90:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        elif self._rotation == 180:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        elif self._rotation == 270:
            bgr = cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return True, bgr

    def grab(self) -> bool:
        if not self.isOpened():
            return False
        return bool(self._decoder.grabFrame())

    def get(self, prop_id: int) -> float:
        if not self.isOpened():
            return 0.0
        rotated = self._rotation in (90, 270)
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._height if rotated else self._width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._width if rotated else self._height)
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            return float(self._decoder.getCurrentFrameIndex())
        return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        if not self.isOpened():
            return False
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            return bool(self._decoder.seekToFrame(max(0, int(value))))
        return False

    def release(self) -> None:
        self._opened = False
        if self._decoder is not None:
            try:
                self._decoder.release()
            except Exception:
                pass
            self._decoder = None

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def open_capture(path: str):
    """Open *path* for video reading, using Android MediaCodec on Android APKs."""
    if os.environ.get("TR_ANDROID") == "1" and isinstance(path, str):
        ac = AndroidVideoCapture(path)
        if ac.isOpened():
            return ac
        ac.release()
        if _MJPEG_API is not None:
            alt = cv2.VideoCapture(path, _MJPEG_API)
            if alt.isOpened():
                return alt
            alt.release()
    return cv2.VideoCapture(path)


# ----------------------------------------------------------------------------
#  OpenCV helpers
# ----------------------------------------------------------------------------
def _count_frames(path: str) -> tuple[int, int, int]:
    cap = open_capture(path)
    n, w, h = 0, 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if n == 0:
                h, w = frame.shape[:2]
            n += 1
    finally:
        cap.release()
    return n, w, h


def backend_limited(cap) -> bool:
    """True when the capture cannot report its length (and so cannot seek)."""
    if isinstance(cap, AndroidVideoCapture):
        return False
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0
    except Exception:
        return True


def probe(path: str, cap=None) -> dict[str, Any]:
    """Return width, height, fps, frame_count and whether fps is a guess.

    Uses the capture's own values when they are valid, then the container's,
    then decodes the whole file to count frames.
    """
    own = cap is None
    if own:
        cap = open_capture(path)
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        if own:
            cap.release()
    if fps != fps or fps > 1e6:  # NaN or nonsense
        fps = 0.0
    limited = (n <= 0) and not isinstance(cap, AndroidVideoCapture)
    if w <= 0 or h <= 0 or fps <= 0 or n <= 0:
        ci = container_info(path) or {}
        w = w if w > 0 else int(ci.get("width", 0))
        h = h if h > 0 else int(ci.get("height", 0))
        fps = fps if fps > 0 else float(ci.get("fps", 0.0))
        n = n if n > 0 else int(ci.get("frame_count", 0))
    if n <= 0 or w <= 0 or h <= 0:
        cn, cw, ch = _count_frames(path)
        n = n if n > 0 else cn
        w = w if w > 0 else cw
        h = h if h > 0 else ch
    fps_guessed = fps <= 0
    if fps_guessed:
        fps = DEFAULT_FPS
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "frame_count": n,
        "fps_guessed": fps_guessed,
        "seekable": not limited,
    }


def seek(cap, path: str, index: int, seekable: bool = True):
    """Position *cap* so the next read returns frame *index*.

    Returns the capture to use from now on (a new one when the backend cannot
    seek and the file had to be reopened).
    """
    index = max(0, int(index))
    if seekable or isinstance(cap, AndroidVideoCapture):
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        return cap
    cap.release()
    cap = open_capture(path)
    for _ in range(index):
        if not cap.grab():
            break
    return cap
