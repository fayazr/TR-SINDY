#!/usr/bin/env python3
"""Build a self-extracting Linux installer for Turbulence Realm SINDy.

Combines the installer header script (installer/trsindy-installer.sh) with
a tar.gz archive of the one-folder PyInstaller output to create a single
``.run`` file that users can execute directly.

Usage::

    # Prerequisite: build the one-folder PyInstaller output first
    pyinstaller TurbulenceRealmSINDy.spec

    # Then build the installer
    python scripts/build_linux_installer.py

    # Output: installer/TurbulenceRealmSINDy-2.2.0-Linux-Installer.run
"""

from __future__ import annotations

import os
import stat
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INSTALLER_DIR = os.path.join(ROOT, "installer")
HEADER_SCRIPT = os.path.join(INSTALLER_DIR, "trsindy-installer.sh")
# PyInstaller one-folder output lives under build/dist (see scripts/build.py)
DIST_FOLDER_CANDIDATES = [
    os.path.join(ROOT, "build", "dist", "TurbulenceRealmSINDy"),
    os.path.join(ROOT, "dist", "TurbulenceRealmSINDy"),
]
APP_VERSION = "2.2.0"
APP_SHORT = "TurbulenceRealmSINDy"


def main():
    if not os.path.isfile(HEADER_SCRIPT):
        print(f"ERROR: Header script not found: {HEADER_SCRIPT}")
        sys.exit(1)

    dist_folder = next((p for p in DIST_FOLDER_CANDIDATES if os.path.isdir(p)), None)
    if dist_folder is None:
        print(f"ERROR: PyInstaller output not found in any of: {DIST_FOLDER_CANDIDATES}")
        print("Run 'pyinstaller TurbulenceRealmSINDy.spec' first to build the one-folder output.")
        sys.exit(1)

    os.makedirs(INSTALLER_DIR, exist_ok=True)

    archive_path = os.path.join(INSTALLER_DIR, "payload.tar.gz")
    print(f"Creating archive: {archive_path}")
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(dist_folder, arcname=os.path.basename(dist_folder))

    archive_size = os.path.getsize(archive_path) / (1024 * 1024)
    print(f"  Archive size: {archive_size:.1f} MB")

    installer_name = f"{APP_SHORT}-{APP_VERSION}-Linux-Installer.run"
    installer_path = os.path.join(INSTALLER_DIR, installer_name)
    print(f"Creating installer: {installer_path}")

    with open(HEADER_SCRIPT, "rb") as header, \
         open(archive_path, "rb") as archive, \
         open(installer_path, "wb") as out:
        out.write(header.read())
        out.write(archive.read())

    st = os.stat(installer_path)
    os.chmod(installer_path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    installer_size = os.path.getsize(installer_path) / (1024 * 1024)
    print(f"  Installer size: {installer_size:.1f} MB")

    os.remove(archive_path)

    print(f"\nDone! Installer: {installer_path}")
    print(f"Run it with: ./{installer_name}")


if __name__ == "__main__":
    main()
