#!/usr/bin/env bash
# Reproducible build script for Drishti Vision Windows x86_64 portable bundle.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${TR_VERSION:-3.0.6}"
PY_WIN_VER="${TR_PY_WIN_VER:-3.12.9}"
WINDIR="$ROOT/build/windows"
CACHE="$ROOT/build/.cache"
OUT_ZIP="$ROOT/build/DrishtiVision-${VERSION}-windows-x86_64.zip"

mkdir -p "$WINDIR" "$CACHE"

echo "==> Exporting Godot Windows Desktop release binary..."
rm -f "$WINDIR/TurbulenceRealmSINDy.exe"
(cd "$ROOT/godot" && godot --headless --export-release "Windows Desktop" "../build/windows/DrishtiVision.exe")

PY_ZIP="$CACHE/python-${PY_WIN_VER}-embed-amd64.zip"
if [ ! -f "$PY_ZIP" ]; then
  echo "==> Downloading official Python ${PY_WIN_VER} Windows x86_64 embeddable package..."
  curl -fL "https://www.python.org/ftp/python/${PY_WIN_VER}/python-${PY_WIN_VER}-embed-amd64.zip" -o "$PY_ZIP"
fi

echo "==> Unpacking embeddable Python into $WINDIR/python..."
rm -rf "$WINDIR/python"
mkdir -p "$WINDIR/python/Lib/site-packages"
unzip -q "$PY_ZIP" -d "$WINDIR/python"

cat > "$WINDIR/python/python312._pth" << 'EOF'
python312.zip
.
Lib/site-packages
../backend

# Uncomment to run site.main() automatically
import site
EOF

TORCH_INDEX_URL="${TR_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
if [ -n "${TR_TORCH_SPEC:-}" ]; then
  TORCH_SPEC="$TR_TORCH_SPEC"
elif [[ "$TORCH_INDEX_URL" == */cpu ]]; then
  TORCH_SPEC="torch==2.15.0+cpu"
else
  TORCH_SPEC="torch"
fi

echo "==> Installing full Windows x86_64 scientific & ML wheels (PyTorch index: $TORCH_INDEX_URL)..."
uv pip install --link-mode=copy \
  --python-platform x86_64-pc-windows-msvc \
  --python-version 3.12 \
  --target "$WINDIR/python/Lib/site-packages" \
  --extra-index-url "$TORCH_INDEX_URL" \
  --index-strategy unsafe-best-match \
  numpy scipy opencv-contrib-python-headless matplotlib pysindy scikit-learn pandas \
  h5py pyarrow netCDF4 pykrige onnx "$TORCH_SPEC"

echo "==> Copying tr_sindy_app backend..."
rm -rf "$WINDIR/backend/tr_sindy_app"
mkdir -p "$WINDIR/backend"
rsync -a --exclude='__pycache__' --exclude='*.pyc' \
  "$ROOT/src/tr_sindy_app/" "$WINDIR/backend/tr_sindy_app/"

echo "==> Adding drishti-cli.cmd command-line launcher..."
printf '@echo off\r\nsetlocal\r\nset PYTHONNOUSERSITE=1\r\n"%%~dp0python\\python.exe" -m tr_sindy_app.cli %%*\r\nexit /b %%ERRORLEVEL%%\r\n' > "$WINDIR/drishti-cli.cmd"

echo "==> Creating portable zip archive..."
rm -f "$OUT_ZIP"
(cd "$WINDIR" && zip -q -r "$OUT_ZIP" .)

OUT_EXE="$ROOT/build/DrishtiVision-${VERSION}-windows-x86_64.exe"
if command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
  echo "==> Building single-file Windows executable ($OUT_EXE)..."
  SFX_TMP="$CACHE/sfx"
  mkdir -p "$SFX_TMP"
  cat > "$SFX_TMP/app.rc" << RCEOF
1 ICON "$ROOT/godot/icon.ico"
RCEOF
  x86_64-w64-mingw32-windres "$SFX_TMP/app.rc" -O coff -o "$SFX_TMP/app.res"
  x86_64-w64-mingw32-gcc -O2 -s -mwindows -municode \
    -DAPP_DIR='L"DrishtiVision"' \
    -DAPP_VERSION="L\"${VERSION}\"" \
    -DAPP_EXE='L"DrishtiVision.exe"' \
    "$ROOT/scripts/win_sfx_stub.c" "$SFX_TMP/app.res" \
    -o "$SFX_TMP/stub.exe" -lshell32
  python3 - "$SFX_TMP/stub.exe" "$OUT_ZIP" "$OUT_EXE" << 'PYEOF'
import struct, sys
stub_p, zip_p, out_p = sys.argv[1:4]
with open(stub_p, "rb") as f:
    stub = f.read()
with open(zip_p, "rb") as f:
    payload = f.read()
trailer = struct.pack("<QQ16s", len(stub), len(payload), b"TRSFX_ZIP_V1\x00\x00\x00\x00")
with open(out_p, "wb") as f:
    f.write(stub)
    f.write(payload)
    f.write(trailer)
PYEOF
  ls -lh "$OUT_EXE"
fi
ls -lh "$WINDIR/DrishtiVision.exe" "$OUT_ZIP"
