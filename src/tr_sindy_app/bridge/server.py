"""Dual-transport (stdio & TCP) newline-delimited JSON-RPC server for TR-SINDy.

Protocol:
- Request:  {"id": n, "method": "...", "params": {...}}
- Response: {"id": n, "result": ...} or {"id": n, "error": {"message": ..., "type": ...}}
- Events:   {"event": "progress"|"log"|"preview"|"done", "job": "...", ...}

In stdio mode, stdout is strictly protocol-only: all Python logging and
stray print() calls are redirected to stderr.
"""

from __future__ import annotations

import json
import logging
import math
import socket
import sys
import threading
import traceback
from typing import Any, Callable, Optional, TextIO

import numpy as np

from .handlers import SindySession


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return str(obj)


def _encode_line(payload: dict[str, Any]) -> str:
    clean = _sanitize_json(payload)
    return json.dumps(clean, default=_json_default, allow_nan=False) + "\n"


class SindyBridge:
    """Dispatches JSON-RPC requests onto a :class:`SindySession`."""

    def __init__(self, session: Optional[SindySession] = None) -> None:
        self.session = session or SindySession()
        self._write_lock = threading.Lock()
        self._emit_fn: Optional[Callable[[dict[str, Any]], None]] = None

    def set_emitter(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._emit_fn = fn
        self.session.set_emitter(fn)

    def emit(self, event: dict[str, Any]) -> None:
        if self._emit_fn is not None:
            self._emit_fn(event)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if not isinstance(params, dict):
            return {
                "id": req_id,
                "error": {"message": "params must be a JSON object", "type": "ValueError"},
            }
        try:
            result = self.session.dispatch(method, params)
            return {"id": req_id, "result": result}
        except Exception as exc:
            tb = traceback.format_exc()
            sys.stderr.write(f"[bridge] error in {method}: {exc}\n{tb}\n")
            sys.stderr.flush()
            return {
                "id": req_id,
                "error": {"message": str(exc), "type": type(exc).__name__},
            }

    def close(self) -> None:
        self.session.close()


def _configure_stderr_logging() -> None:
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def serve_stdio(
    in_stream: Optional[TextIO] = None,
    out_stream: Optional[TextIO] = None,
    bridge: Optional[SindyBridge] = None,
) -> None:
    """Run the JSON-RPC loop over stdio (newline-delimited JSON)."""
    _configure_stderr_logging()
    protocol_out = out_stream or sys.stdout
    protocol_in = in_stream or sys.stdin
    # Redirect sys.stdout so stray print() calls never corrupt the JSON stream.
    orig_stdout = sys.stdout
    if out_stream is None:
        sys.stdout = sys.stderr

    br = bridge or SindyBridge()
    write_lock = threading.Lock()

    def write_msg(msg: dict[str, Any]) -> None:
        line = _encode_line(msg)
        with write_lock:
            protocol_out.write(line)
            protocol_out.flush()

    br.set_emitter(write_msg)

    try:
        for raw_line in protocol_in:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                write_msg(
                    {
                        "id": None,
                        "error": {"message": f"Invalid JSON: {exc}", "type": "JSONDecodeError"},
                    }
                )
                continue
            if req.get("method") == "shutdown":
                write_msg({"id": req.get("id"), "result": {"ok": True}})
                break
            resp = br.handle_request(req)
            write_msg(resp)
    finally:
        br.close()
        if out_stream is None:
            sys.stdout = orig_stdout


def serve_tcp(
    host: str = "127.0.0.1",
    port: int = 18765,
    stop_event: Optional[threading.Event] = None,
    ready_cb: Optional[Callable[[int], None]] = None,
) -> None:
    """Serve the JSON-RPC bridge over TCP (single client at a time).

    Thread-friendly and signal-handler-free so it can be called directly
    from embedded Python on Android or from a background thread in tests.
    """
    _configure_stderr_logging()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    actual_port = srv.getsockname()[1]
    srv.listen(1)
    srv.settimeout(0.5)
    sys.stderr.write(f"[bridge] listening on tcp://{host}:{actual_port}\n")
    sys.stderr.flush()
    if ready_cb is not None:
        ready_cb(actual_port)

    try:
        while stop_event is None or not stop_event.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            sys.stderr.write(f"[bridge] client connected: {addr}\n")
            sys.stderr.flush()
            _handle_tcp_client(conn, stop_event)
            sys.stderr.write(f"[bridge] client disconnected: {addr}\n")
            sys.stderr.flush()
    finally:
        try:
            srv.close()
        except OSError:
            pass


def _handle_tcp_client(conn: socket.socket, stop_event: Optional[threading.Event]) -> None:
    br = SindyBridge()
    write_lock = threading.Lock()

    def write_msg(msg: dict[str, Any]) -> None:
        data = _encode_line(msg).encode("utf-8")
        with write_lock:
            try:
                conn.sendall(data)
            except OSError:
                pass

    br.set_emitter(write_msg)
    conn.settimeout(0.5)
    buf = b""
    try:
        while stop_event is None or not stop_event.is_set():
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    write_msg(
                        {
                            "id": None,
                            "error": {
                                "message": f"Invalid JSON: {exc}",
                                "type": "JSONDecodeError",
                            },
                        }
                    )
                    continue
                if req.get("method") == "shutdown":
                    write_msg({"id": req.get("id"), "result": {"ok": True}})
                    return
                resp = br.handle_request(req)
                write_msg(resp)
    finally:
        br.close()
        try:
            conn.close()
        except OSError:
            pass
