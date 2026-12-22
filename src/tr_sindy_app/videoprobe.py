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

DEFAULT_FPS = 30.0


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
#  OpenCV helpers
# ----------------------------------------------------------------------------
def _count_frames(path: str) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(path)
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
        cap = cv2.VideoCapture(path)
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
    limited = n <= 0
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
    if seekable:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        return cap
    cap.release()
    cap = cv2.VideoCapture(path)
    for _ in range(index):
        if not cap.grab():
            break
    return cap
