#!/usr/bin/env python3
"""Build the Windows installer for Turbulence Realm — SINDy.

This is a convenience wrapper that:

    1. Runs the PyInstaller one-folder build via ``scripts/build.py``.
    2. Compiles the Inno Setup script (``TurbulenceRealmSINDy.iss``)
       to produce ``installer/TurbulenceRealmSINDy-<ver>-Setup.exe``.

It is intended to be run on a Windows machine that has both Python
(with PyInstaller) and Inno Setup 6 installed.  On Linux/macOS only
step 1 is performed (Inno Setup is Windows-only); use it to verify
the PyInstaller bundle builds cleanly before running the full
installer build on Windows.

Usage::

    # Full build (PyInstaller + Inno Setup)
    python scripts/build_windows_installer.py

    # Skip PyInstaller, just re-compile the installer from an
    # existing build\\dist\\TurbulenceRealmSINDy\\ folder
    python scripts/build_windows_installer.py --installer-only

    # Clean previous builds first
    python scripts/build_windows_installer.py --clean
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISS_FILE = os.path.join(ROOT, "TurbulenceRealmSINDy.iss")
DIST_DIR = os.path.join(ROOT, "build", "dist", "TurbulenceRealmSINDy")
INSTALLER_DIR = os.path.join(ROOT, "installer")


def _find_iscc() -> str | None:
    """Locate the Inno Setup compiler (ISCC.exe)."""
    # Standard install location
    candidates = [
        r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        r"C:\Program Files\Inno Setup 6\ISCC.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # PATH lookup
    p = shutil.which("ISCC") or shutil.which("iscc")
    return p


def build_pyinstaller(clean: bool = False) -> int:
    """Run the PyInstaller build via scripts/build.py."""
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "build.py")]
    if clean:
        cmd.append("--clean")
    print(f">>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=ROOT)


def build_installer() -> int:
    """Compile the .iss with Inno Setup to produce the Setup.exe."""
    if not os.path.exists(DIST_DIR):
        print(f"ERROR: PyInstaller output not found at {DIST_DIR}")
        print("       Run without --installer-only first, or run scripts/build.py.")
        return 1
    iscc = _find_iscc()
    if iscc is None:
        print("ERROR: Inno Setup compiler (ISCC.exe) not found.")
        print("       Install Inno Setup 6 from https://jrsoftware.org/isdl.php")
        print("       and re-run this script on Windows.")
        return 2
    os.makedirs(INSTALLER_DIR, exist_ok=True)
    cmd = [iscc, ISS_FILE]
    print(f">>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(
        description="Build the Windows installer for Turbulence Realm SINDy")
    parser.add_argument("--installer-only", action="store_true",
                        help="Skip PyInstaller; just re-compile the .iss")
    parser.add_argument("--clean", action="store_true",
                        help="Clean build/ before building")
    args = parser.parse_args()

    if not args.installer_only:
        rc = build_pyinstaller(clean=args.clean)
        if rc != 0:
            return rc

    rc = build_installer()
    if rc == 0:
        print(f"\nInstaller build complete! Output in {INSTALLER_DIR}/")
    return rc


if __name__ == "__main__":
    sys.exit(main())
