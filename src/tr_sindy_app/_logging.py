"""Logging configuration for TR-SINDy.

All modules use ``logging.getLogger(__name__)`` so that the application can
attach handlers (stderr for the CLI and JSON-RPC bridge) without changing
call sites. A ``NullHandler`` is installed by default so that library use
without a handler never emits "No handlers could be found".
"""

from __future__ import annotations

import logging
import sys

_PACKAGE_LOGGER = "tr_sindy_app"

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATEFMT = "%H:%M:%S"


def configure_cli_logging(verbose: bool = False) -> None:
    """Attach a stderr handler to the package logger.

    Call once at CLI entry. Idempotent — repeated calls replace the
    existing console handler rather than stacking duplicates.
    """
    root = logging.getLogger(_PACKAGE_LOGGER)
    level = logging.DEBUG if verbose else logging.INFO
    root.setLevel(level)
    for h in list(root.handlers):
        if getattr(h, "_tr_sindy_console", False):
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, _LOG_DATEFMT))
    handler._tr_sindy_console = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a NullHandler attached (library-safe)."""
    log = logging.getLogger(name)
    if not log.handlers:
        log.addHandler(logging.NullHandler())
    return log
