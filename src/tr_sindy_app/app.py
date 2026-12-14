"""Godot 4.7 frontend launcher for Turbulence Realm - SINDy.

Resolves the Godot runtime (``GODOT`` env var, exported binary in ``build/``,
or ``godot`` / ``godot4`` on ``PATH``) and launches the ``godot/`` project.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _find_exported_binary(root: Path) -> Path | None:
    candidates = [
        root / "build" / "linux" / "TurbulenceRealmSINDy.x86_64",
        root / "build" / "windows" / "TurbulenceRealmSINDy.exe",
    ]
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _find_godot() -> str | None:
    env_bin = os.environ.get("GODOT")
    if env_bin and shutil.which(env_bin):
        return env_bin
    if env_bin and Path(env_bin).is_file():
        return env_bin
    for name in ("godot", "godot4"):
        found = shutil.which(name)
        if found:
            return found
    local = Path.home() / ".local" / "bin" / "godot"
    if local.is_file():
        return str(local)
    return None


def main(argv: list[str] | None = None) -> int:
    """Launch the Turbulence Realm - SINDy Godot application."""
    extra = list(sys.argv[1:] if argv is None else argv)
    root = _repo_root()
    godot_dir = root / "godot"

    godot_bin = _find_godot()
    if godot_bin and godot_dir.is_dir():
        cmd = [godot_bin, "--path", str(godot_dir), *extra]
        return subprocess.call(cmd)

    exported = _find_exported_binary(root)
    if exported is not None:
        return subprocess.call([str(exported), *extra])

    sys.stderr.write(
        "Could not find Godot 4.7 ('godot'/'godot4' on PATH or GODOT env var) "
        "or an exported binary in build/.\n"
        "You can still run the CLI (`tr-sindy-cli`) or backend bridge "
        "(`python -m tr_sindy_app.bridge`).\n"
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
