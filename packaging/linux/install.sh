#!/usr/bin/env bash
# Installs ZIA for the current user (no root needed): binary, menu entry,
# icon and the .zia file type. Run from the extracted release folder.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
bin="$HOME/.local/bin"; share="$HOME/.local/share"
mkdir -p "$bin" "$share/applications" "$share/mime/packages" \
         "$share/icons/hicolor/512x512/apps" "$share/icons/hicolor/512x512/mimetypes"
install -m 755 "$here/zia" "$bin/zia"
install -m 644 "$here/zia.desktop" "$share/applications/zia.desktop"
install -m 644 "$here/zia-mime.xml" "$share/mime/packages/zia.xml"
install -m 644 "$here/zia.png" "$share/icons/hicolor/512x512/apps/zia.png"
install -m 644 "$here/zia.png" "$share/icons/hicolor/512x512/mimetypes/application-x-zia.png"
update-mime-database "$share/mime" >/dev/null 2>&1 || true
update-desktop-database "$share/applications" >/dev/null 2>&1 || true
gtk-update-icon-cache "$share/icons/hicolor" >/dev/null 2>&1 || true
xdg-mime default zia.desktop application/x-zia >/dev/null 2>&1 || true
echo "ZIA installed. Open it from the app menu or run: zia"
case ":$PATH:" in *":$bin:"*) ;; *) echo "Note: add $bin to your PATH to use 'zia' in the terminal." ;; esac
