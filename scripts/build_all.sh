#!/usr/bin/env bash
# Build all Drishti Vision 3.0.3 release targets:
#   1. Linux x86_64 AppImage (with bundled Python 3.12)
#   2. Windows x86_64 portable .exe + .zip (with embeddable Python 3.12)
#   3. Android arm64 APK (signed, with embedded Chaquopy Python 3.10 + TRPython plugin)
#
# Usage:
#   scripts/build_all.sh                 # build all three platforms
#   scripts/build_all.sh linux windows   # build specific platform(s)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -eq 0 ]; then
  TARGETS=(linux windows android)
else
  TARGETS=("$@")
fi

for target in "${TARGETS[@]}"; do
  case "$target" in
    linux)
      echo "================ LINUX APPIMAGE ================"
      "$SCRIPT_DIR/build_linux_appimage.sh"
      ;;
    windows)
      echo "================ WINDOWS x86_64 ================"
      "$SCRIPT_DIR/build_windows_bundle.sh"
      ;;
    android)
      echo "================ ANDROID arm64 ================="
      "$SCRIPT_DIR/build_android_apk.sh"
      ;;
    *)
      echo "Unknown target: $target (expected: linux, windows, android)" >&2
      exit 1
      ;;
  esac
done

echo "================ BUILD SUMMARY ================="
ls -lh \
  "$SCRIPT_DIR/../build/linux/DrishtiVision.x86_64" \
  "$SCRIPT_DIR/../build/DrishtiVision-3.0.3-x86_64.AppImage" \
  "$SCRIPT_DIR/../build/windows/DrishtiVision.exe" \
  "$SCRIPT_DIR/../build/DrishtiVision-3.0.3-windows-x86_64.zip" \
  "$SCRIPT_DIR/../build/android/DrishtiVision-arm64.apk" 2>/dev/null || true
