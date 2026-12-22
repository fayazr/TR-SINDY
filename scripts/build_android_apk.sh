#!/usr/bin/env bash
# Reproducible build script for Drishti Vision Android arm64 APK
# with embedded Chaquopy Python 3.10 + TRPython GodotPlugin.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_APK="$ROOT/build/android/DrishtiVision-arm64.apk"

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
export ANDROID_HOME="${ANDROID_HOME:-$HOME/Android/Sdk}"
export ANDROID_SDK_ROOT="${ANDROID_SDK_ROOT:-$ANDROID_HOME}"
export TR_CHAQUO_PYTHON="${TR_CHAQUO_PYTHON:-$(readlink -f "$(uv python find 3.10)")}"
export TMPDIR="$ROOT/build/.tmp"
export GRADLE_OPTS="${GRADLE_OPTS:-} -Djava.io.tmpdir=$TMPDIR"

mkdir -p "$ROOT/android" "$ROOT/build/android" "$TMPDIR"

KEYSTORE_PATH="${TR_KEYSTORE_PATH:-$ROOT/android/debug.keystore}"
KEYSTORE_USER="${TR_KEYSTORE_USER:-androiddebugkey}"
KEYSTORE_PASS="${TR_KEYSTORE_PASS:-android}"

if [ -z "${TR_KEYSTORE_PATH:-}" ] && [ ! -f "$KEYSTORE_PATH" ]; then
  echo "==> Generating debug keystore at $KEYSTORE_PATH..."
  keytool -genkeypair -v \
    -keystore "$KEYSTORE_PATH" \
    -storepass "$KEYSTORE_PASS" -keypass "$KEYSTORE_PASS" \
    -alias "$KEYSTORE_USER" \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US"
elif [ ! -f "$KEYSTORE_PATH" ]; then
  echo "ERROR: Release keystore not found at TR_KEYSTORE_PATH=$KEYSTORE_PATH" >&2
  exit 1
fi

PRESETS_CFG="$ROOT/godot/export_presets.cfg"
PRESETS_BACKUP=""
if [ -n "${TR_KEYSTORE_PATH:-}" ] || [ -n "${TR_KEYSTORE_USER:-}" ] || [ -n "${TR_KEYSTORE_PASS:-}" ]; then
  echo "==> Applying release keystore override ($KEYSTORE_PATH, alias=$KEYSTORE_USER)..."
  PRESETS_BACKUP="$TMPDIR/export_presets.cfg.bak.$$"
  cp "$PRESETS_CFG" "$PRESETS_BACKUP"
  trap 'if [ -n "$PRESETS_BACKUP" ] && [ -f "$PRESETS_BACKUP" ]; then mv -f "$PRESETS_BACKUP" "$PRESETS_CFG"; fi' EXIT
  "$TR_CHAQUO_PYTHON" - "$PRESETS_CFG" "$KEYSTORE_PATH" "$KEYSTORE_USER" "$KEYSTORE_PASS" << 'PY'
import re, sys
cfg_path, ks_path, ks_user, ks_pass = sys.argv[1:5]
with open(cfg_path, "r", encoding="utf-8") as f:
    text = f.read()
text = re.sub(r'^keystore/release=.*$', f'keystore/release="{ks_path}"', text, flags=re.MULTILINE)
text = re.sub(r'^keystore/release_user=.*$', f'keystore/release_user="{ks_user}"', text, flags=re.MULTILINE)
text = re.sub(r'^keystore/release_password=.*$', f'keystore/release_password="{ks_pass}"', text, flags=re.MULTILINE)
with open(cfg_path, "w", encoding="utf-8") as f:
    f.write(text)
PY
fi

echo "==> Syncing tr_sindy_app into godot/android/build/src/main/python/..."
mkdir -p "$ROOT/godot/android/build/src/main/python"
rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
  "$ROOT/src/tr_sindy_app/" \
  "$ROOT/godot/android/build/src/main/python/tr_sindy_app/"

# pysindy: Chaquopy's pip resolves "pysindy" to 1.4.2, which imports cvxpy
# (no Android build), so SINDy never loaded on the phone. Vendor the pure-Python
# 1.7.5 instead (cvxpy optional; its scs/cmake metadata deps are not imported),
# and drop its pkg_resources version lookup (setuptools is not bundled).
PYSINDY_VERSION="1.7.5"
echo "==> Vendoring pysindy $PYSINDY_VERSION into the APK's Python path..."
VEND="$TMPDIR/pysindy_vendor"
rm -rf "$VEND" && mkdir -p "$VEND"
uvx -q pip download -q --no-deps "pysindy==$PYSINDY_VERSION" -d "$VEND"
"$TR_CHAQUO_PYTHON" - "$VEND" "$ROOT/godot/android/build/src/main/python" "$PYSINDY_VERSION" << 'PY'
import glob, os, re, shutil, sys, zipfile
vend, dest, ver = sys.argv[1:4]
whl = glob.glob(os.path.join(vend, "pysindy-*.whl"))[0]
zipfile.ZipFile(whl).extractall(vend)
target = os.path.join(dest, "pysindy")
shutil.rmtree(target, ignore_errors=True)
shutil.copytree(os.path.join(vend, "pysindy"), target, ignore=shutil.ignore_patterns("__pycache__"))
init = os.path.join(target, "__init__.py")
src = open(init, encoding="utf-8").read()
new = re.sub(
    r"from pkg_resources import DistributionNotFound\nfrom pkg_resources import get_distribution\n\n"
    r"try:\n    __version__ = get_distribution\(__name__\)\.version\nexcept DistributionNotFound:\n    pass\n",
    f'__version__ = "{ver}"  # vendored for Android: no pkg_resources\n',
    src,
)
assert new != src, "pysindy __init__ layout changed; update the vendoring patch"
open(init, "w", encoding="utf-8").write(new)
print("vendored", target)
PY

printf '4.7.2.stable' > "$ROOT/godot/android/.build_version"
touch "$ROOT/godot/android/build/.gdignore"

echo "==> Exporting signed Android arm64 APK via Godot + Gradle + Chaquopy..."
(cd "$ROOT/godot" && godot --headless --export-release "Android" "../build/android/DrishtiVision-arm64.apk")

APKSIGNER="$(ls -1 "$ANDROID_HOME"/build-tools/*/apksigner | sort -V | tail -n 1)"
echo "==> Verifying APK signature with $APKSIGNER..."
"$APKSIGNER" verify --verbose "$OUT_APK"
ls -lh "$OUT_APK"
