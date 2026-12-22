#!/usr/bin/env bash
# Reproducible build script for Drishti Vision Linux x86_64 AppImage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${TR_VERSION:-3.0.4}"
LINUX_DIR="$ROOT/build/linux"
APPDIR="$ROOT/build/AppDir"
OUT_APPIMAGE="$ROOT/build/DrishtiVision-${VERSION}-x86_64.AppImage"

mkdir -p "$LINUX_DIR"

echo "==> Exporting Godot Linux release binary..."
(cd "$ROOT/godot" && godot --headless --export-release "Linux" "../build/linux/DrishtiVision.x86_64")

echo "==> Preparing AppDir at $APPDIR..."
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin/backend" "$APPDIR/usr/bin/python"

cp "$LINUX_DIR/DrishtiVision.x86_64" "$APPDIR/usr/bin/DrishtiVision.x86_64"
chmod +x "$APPDIR/usr/bin/DrishtiVision.x86_64"

PY_BIN="$(readlink -f "$(uv python find 3.12)")"
PY_ROOT="$(dirname "$(dirname "$PY_BIN")")"
echo "==> Bundling relocatable Python 3.12 from $PY_ROOT..."
cp -a "$PY_ROOT/." "$APPDIR/usr/bin/python/"
rm -f "$APPDIR/usr/bin/python/lib/python3.12/EXTERNALLY-MANAGED"

TORCH_INDEX_URL="${TR_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
if [ -n "${TR_TORCH_SPEC:-}" ]; then
  TORCH_SPEC="$TR_TORCH_SPEC"
elif [[ "$TORCH_INDEX_URL" == */cpu ]]; then
  TORCH_SPEC="torch==2.15.0+cpu"
else
  TORCH_SPEC="torch"
fi

echo "==> Installing full Python scientific & ML stack (PyTorch index: $TORCH_INDEX_URL) into bundled runtime..."
uv pip install --link-mode=copy \
  --python "$APPDIR/usr/bin/python/bin/python3" \
  --target "$APPDIR/usr/bin/python/lib/python3.12/site-packages" \
  --extra-index-url "$TORCH_INDEX_URL" \
  --index-strategy unsafe-best-match \
  numpy scipy opencv-contrib-python-headless matplotlib pysindy scikit-learn pandas \
  h5py pyarrow netCDF4 pykrige onnx "$TORCH_SPEC"

echo "==> Copying tr_sindy_app backend..."
rsync -a --exclude='__pycache__' --exclude='*.pyc' \
  "$ROOT/src/tr_sindy_app/" "$APPDIR/usr/bin/backend/tr_sindy_app/"

# Prune stdlib test/GUI modules not used by the headless backend
rm -rf "$APPDIR/usr/bin/python/lib/python3.12/test" \
       "$APPDIR/usr/bin/python/lib/python3.12/idlelib" \
       "$APPDIR/usr/bin/python/lib/python3.12/tkinter" \
       "$APPDIR/usr/bin/python/include"

echo "==> Generating 256x256 icon, AppRun, and desktop entry..."
"$APPDIR/usr/bin/python/bin/python3" -c "
import cv2
img = cv2.imread('$ROOT/godot/icon.png', cv2.IMREAD_UNCHANGED)
resized = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
cv2.imwrite('$APPDIR/drishti-vision.png', resized)
"

cat > "$APPDIR/AppRun" << 'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
# Command-line mode: "DrishtiVision-*.AppImage cli <args>", or call the
# AppImage through a symlink named drishti-cli.
run_cli() {
  PYTHONPATH="$HERE/usr/bin/backend" PYTHONNOUSERSITE=1 \
    exec "$HERE/usr/bin/python/bin/python3" -m tr_sindy_app.cli "$@"
}
case "$(basename "${ARGV0:-$0}")" in
  drishti-cli*) run_cli "$@" ;;
esac
if [ "$1" = "cli" ] || [ "$1" = "--cli" ]; then
  shift
  run_cli "$@"
fi
exec "$HERE/usr/bin/DrishtiVision.x86_64" "$@"
EOF
chmod +x "$APPDIR/AppRun"

cat > "$APPDIR/drishti-vision.desktop" << 'EOF'
[Desktop Entry]
Type=Application
Name=Drishti Vision
Comment=Video-based fluid-flow analysis with sparse identification of nonlinear dynamics
Exec=DrishtiVision.x86_64
Icon=drishti-vision
Categories=Science;Physics;
Terminal=false
EOF

echo "==> Verifying bundled Python bridge in isolated environment..."
printf '{"id":1,"method":"ping","params":{}}\n{"id":2,"method":"shutdown","params":{}}\n' | \
  env -i PATH=/usr/bin:/bin HOME="$HOME" PYTHONPATH="$APPDIR/usr/bin/backend" \
  "$APPDIR/usr/bin/python/bin/python3" -u -m tr_sindy_app.bridge

echo "==> Verifying bundled drishti-cli..."
env -i PATH=/usr/bin:/bin HOME="$HOME" "$APPDIR/AppRun" cli --version

echo "==> Building AppImage..."
rm -f "${OUT_APPIMAGE}.tmp"
ARCH=x86_64 appimagetool "$APPDIR" "${OUT_APPIMAGE}.tmp"
mv -f "${OUT_APPIMAGE}.tmp" "$OUT_APPIMAGE"
ls -lh "$OUT_APPIMAGE"
