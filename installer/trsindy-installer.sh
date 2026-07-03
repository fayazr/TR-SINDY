#!/bin/bash
# Turbulence Realm — SINDy  Linux Self-Extracting Installer
# This script is a header prepended to a tar.gz archive. When executed,
# it displays the no-liability disclaimer, extracts the app to /opt,
# and creates desktop integration (menu entry + desktop shortcut).
#
# Build: python scripts/build_linux_installer.py
# Run:   ./TurbulenceRealmSINDy-2.2.0-Linux-Installer.run

set -euo pipefail

APP_NAME="Turbulence Realm SINDy"
APP_SHORT="TurbulenceRealmSINDy"
APP_VERSION="2.2.0"
INSTALL_DIR="/opt/${APP_SHORT}"
BIN_NAME="TurbulenceRealmSINDy"
ARCHIVE_MARKER="__ARCHIVE_BELOW__"

# --- Colors ---
if [ -t 1 ]; then
    BOLD="\033[1m"
    GOLD="\033[38;5;178m"
    CREAM="\033[38;5;224m"
    RED="\033[31m"
    GREEN="\033[32m"
    YELLOW="\033[33m"
    RESET="\033[0m"
else
    BOLD=""; GOLD=""; CREAM=""; RED=""; GREEN=""; YELLOW=""; RESET=""
fi

print_banner() {
    echo ""
    echo -e "${GOLD}${BOLD}  ╔══════════════════════════════════════════════════╗${RESET}"
    echo -e "${GOLD}${BOLD}  ║         Turbulence Realm — SINDy                 ║${RESET}"
    echo -e "${GOLD}${BOLD}  ║         Version ${APP_VERSION}                        ║${RESET}"
    echo -e "${GOLD}${BOLD}  ╚══════════════════════════════════════════════════╝${RESET}"
    echo -e "${CREAM}  Video-based Fluid Flow Analysis & SINDy${RESET}"
    echo -e "${CREAM}  www.turbulencerealm.com${RESET}"
    echo ""
}

show_disclaimer() {
    echo -e "${BOLD}========================================================${RESET}"
    echo -e "${BOLD}  DISCLAIMER OF LIABILITY — READ CAREFULLY${RESET}"
    echo -e "${BOLD}========================================================${RESET}"
    echo ""
    cat <<'DISCLAIMER'
Copyright (c) 2026 Fayaz Rasheed. All rights reserved.

By installing or using this software, you agree to the following:

1. NO WARRANTY
   This software is provided "AS IS", without warranty of any kind,
   express or implied, including merchantability, fitness for a
   particular purpose, and non-infringement.

2. NO LIABILITY
   In no event shall the author be liable for any claim, damages, or
   other liability arising from the use of this software. This includes
   loss of data, profits, incorrect analysis results, or any indirect,
   incidental, special, consequential, or punitive damages.

3. USE AT YOUR OWN RISK
   The user assumes all responsibility for the use of this software and
   any decisions made based on its output.

4. SCIENTIFIC ACCURACY
   Measurements and models produced by this software are estimates based
   on optical-flow and sparse-identification algorithms and are subject
   to error.

5. EXPORT COMPLIANCE
   You are responsible for complying with all applicable export control
   laws in your jurisdiction.

If you do not agree with these terms, do not install or use this software.
DISCLAIMER
    echo ""
    echo -e "${BOLD}========================================================${RESET}"
}

ask_yesno() {
    local prompt="$1"
    local default="${2:-y}"
    local answer
    while true; do
        read -rp "$(echo -e "${BOLD}${prompt}${RESET} [Y/n] ")" answer
        answer="${answer:-$default}"
        case "$answer" in
            [Yy]|[Yy][Ee][Ss]) return 0 ;;
            [Nn]|[Nn][Oo]) return 1 ;;
            *) echo "Please answer yes or no." ;;
        esac
    done
}

# --- Find the archive within this script ---
find_archive_offset() {
    local script="$1"
    local line
    line=$(grep -a -n -m 1 "^${ARCHIVE_MARKER}$" "$script" | head -1 | cut -d: -f1)
    if [ -z "$line" ]; then
        echo "ERROR: Archive marker not found. This file may be corrupted." >&2
        exit 1
    fi
    echo $((line + 1))
}

# --- Main ---
print_banner

if [ "$(uname -s)" != "Linux" ]; then
    echo -e "${RED}This installer is for Linux only.${RESET}"
    exit 1
fi

show_disclaimer

if ! ask_yesno "Do you accept the above terms and wish to install?"; then
    echo -e "${YELLOW}Installation cancelled.${RESET}"
    exit 0
fi

echo ""

PREFIX="${PREFIX:-/opt}"
INSTALL_DIR="${PREFIX}/${APP_SHORT}"

if [ "${PREFIX}" = "/opt" ] && [ "$(id -u)" -ne 0 ]; then
    echo -e "${YELLOW}Installing to ${INSTALL_DIR} requires root privileges.${RESET}"
    echo -e "Requesting sudo..."
    sudo -v || {
        echo -e "${RED}Cannot get sudo. Use PREFIX=\$HOME/.local to install without root.${RESET}"
        echo -e "Example: PREFIX=\$HOME/.local ./$0"
        exit 1
    }
    SUDO="sudo"
else
    SUDO=""
fi

echo -e "${BOLD}Installing ${APP_NAME} to ${INSTALL_DIR}...${RESET}"
echo ""

TMPDIR=$(mktemp -d /tmp/trsindy-install.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT

SCRIPT_PATH="$0"
if [ -L "$SCRIPT_PATH" ]; then
    SCRIPT_PATH=$(readlink -f "$SCRIPT_PATH")
fi

OFFSET=$(find_archive_offset "$SCRIPT_PATH")
echo -e "Extracting archive..."
tail -n +"${OFFSET}" "$SCRIPT_PATH" | tar xzf - -C "$TMPDIR"

if [ ! -f "${TMPDIR}/${BIN_NAME}" ]; then
    echo -e "${RED}ERROR: Expected binary '${BIN_NAME}' not found in archive.${RESET}"
    ls -la "$TMPDIR"
    exit 1
fi

if [ -d "$INSTALL_DIR" ]; then
    echo -e "Removing previous installation..."
    $SUDO rm -rf "$INSTALL_DIR"
fi

$SUDO mkdir -p "$INSTALL_DIR"
$SUDO cp -r "${TMPDIR}/"* "$INSTALL_DIR/"
$SUDO chmod +x "${INSTALL_DIR}/${BIN_NAME}"

if [ -f "${TMPDIR}/logo.png" ]; then
    $SUDO cp "${TMPDIR}/logo.png" "${INSTALL_DIR}/logo.png"
elif [ -f "${TMPDIR}/_internal/logo.png" ]; then
    $SUDO cp "${TMPDIR}/_internal/logo.png" "${INSTALL_DIR}/logo.png"
fi

echo -e "${GREEN}✓ Files installed to ${INSTALL_DIR}${RESET}"

# --- Desktop integration ---
DESKTOP_FILE="${INSTALL_DIR}/${APP_SHORT}.desktop"
ICON_PATH="${INSTALL_DIR}/logo.png"

$SUDO tee "$DESKTOP_FILE" > /dev/null <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Turbulence Realm SINDy
GenericName=Fluid Flow SINDy Analysis
Comment=Video-based fluid-flow analysis with Sparse Identification of Nonlinear Dynamics
Exec=${INSTALL_DIR}/${BIN_NAME}
Icon=${ICON_PATH}
Terminal=false
Categories=Science;Physics;DataVisualization;
Keywords=fluid;flow;SINDy;optical;flow;velocity;vorticity;POD;DMD;turbulence;video;analysis;
EOF

$SUDO chmod 644 "$DESKTOP_FILE"

if [ -d "/usr/share/applications" ] && [ -n "$SUDO" ]; then
    $SUDO cp "$DESKTOP_FILE" "/usr/share/applications/${APP_SHORT}.desktop"
    $SUDO chmod 644 "/usr/share/applications/${APP_SHORT}.desktop"
    echo -e "${GREEN}✓ Start menu entry created${RESET}"
fi

if ask_yesno "Create a desktop shortcut?"; then
    DESKTOP_DIR="${HOME}/Desktop"
    if [ ! -d "$DESKTOP_DIR" ]; then
        DESKTOP_DIR="${HOME}/.local/share/applications"
        mkdir -p "$DESKTOP_DIR"
    fi
    cp "$DESKTOP_FILE" "${DESKTOP_DIR}/${APP_SHORT}.desktop"
    chmod +x "${DESKTOP_DIR}/${APP_SHORT}.desktop"
    if command -v gio > /dev/null 2>&1; then
        gio set "${DESKTOP_DIR}/${APP_SHORT}.desktop" metadata::trusted true 2>/dev/null || true
    fi
    echo -e "${GREEN}✓ Desktop shortcut created${RESET}"
fi

if [ -d "/usr/local/bin" ] && [ -n "$SUDO" ]; then
    $SUDO ln -sf "${INSTALL_DIR}/${BIN_NAME}" "/usr/local/bin/${APP_SHORT}"
    echo -e "${GREEN}✓ Command '${APP_SHORT}' available in PATH${RESET}"
fi

# --- Uninstaller ---
UNINSTALL_SCRIPT="${INSTALL_DIR}/uninstall.sh"
$SUDO tee "$UNINSTALL_SCRIPT" > /dev/null <<UNINSTALL_EOF
#!/bin/bash
APP_SHORT="TurbulenceRealmSINDy"
INSTALL_DIR="${INSTALL_DIR}"

if [ -w "\$INSTALL_DIR" ] || [ "\$(id -u)" -eq 0 ]; then
    SUDO=""
else
    echo "Requesting sudo for uninstall..."
    SUDO="sudo"
fi

echo "Uninstalling Turbulence Realm SINDy..."

\$SUDO rm -rf "\$INSTALL_DIR"

if [ -f "/usr/share/applications/\${APP_SHORT}.desktop" ]; then
    \$SUDO rm -f "/usr/share/applications/\${APP_SHORT}.desktop"
fi

if [ -L "/usr/local/bin/\${APP_SHORT}" ]; then
    \$SUDO rm -f "/usr/local/bin/\${APP_SHORT}"
fi

rm -f "\${HOME}/Desktop/\${APP_SHORT}.desktop"
rm -f "\${HOME}/.local/share/applications/\${APP_SHORT}.desktop"

echo "Turbulence Realm SINDy has been uninstalled."
UNINSTALL_EOF
$SUDO chmod +x "$UNINSTALL_SCRIPT"

echo ""
echo -e "${GREEN}${BOLD}═══════════════════════════════════════════════════════${RESET}"
echo -e "${GREEN}${BOLD}  Installation complete!${RESET}"
echo -e "${GREEN}${BOLD}═══════════════════════════════════════════════════════${RESET}"
echo ""
echo -e "  ${BOLD}Location:${RESET}  ${INSTALL_DIR}/${BIN_NAME}"
echo -e "  ${BOLD}Command:${RESET}   ${APP_SHORT}"
echo -e "  ${BOLD}Menu:${RESET}      Applications → Science → Turbulence Realm SINDy"
echo -e "  ${BOLD}Uninstall:${RESET} sudo ${INSTALL_DIR}/uninstall.sh"
echo ""
echo -e "  ${CREAM}www.turbulencerealm.com${RESET}"
echo ""

exit 0

__ARCHIVE_BELOW__
