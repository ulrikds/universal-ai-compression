#!/usr/bin/env bash
# Usage: build_deb.sh <version> <path-to-zia-binary> <out-dir>
set -euo pipefail
ver="$1"; binary="$2"; out="$3"
here="$(cd "$(dirname "$0")" && pwd)"; root="$(cd "$here/../.." && pwd)"
pkg="$(mktemp -d)/zia_${ver}_amd64"
mkdir -p "$pkg/DEBIAN" "$pkg/usr/bin" "$pkg/usr/share/applications" "$pkg/usr/share/mime/packages" \
         "$pkg/usr/share/icons/hicolor/512x512/apps" "$pkg/usr/share/icons/hicolor/512x512/mimetypes"
install -m 755 "$binary" "$pkg/usr/bin/zia"
install -m 644 "$here/zia.desktop" "$pkg/usr/share/applications/zia.desktop"
install -m 644 "$here/zia-mime.xml" "$pkg/usr/share/mime/packages/zia.xml"
install -m 644 "$root/assets/icon-512.png" "$pkg/usr/share/icons/hicolor/512x512/apps/zia.png"
install -m 644 "$root/assets/icon-512.png" "$pkg/usr/share/icons/hicolor/512x512/mimetypes/application-x-zia.png"
cat > "$pkg/DEBIAN/control" <<CTRL
Package: zia
Version: $ver
Section: utils
Priority: optional
Architecture: amd64
Maintainer: ZIA project
Description: ZIA - Universal AI Compression
 Lossless and lossy compressor for AI model weights (.safetensors, .gguf).
 Produces .zia archives. Includes a desktop app and the 'zia' command.
CTRL
cat > "$pkg/DEBIAN/postinst" <<'POST'
#!/bin/sh
update-mime-database /usr/share/mime >/dev/null 2>&1 || true
update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
gtk-update-icon-cache /usr/share/icons/hicolor >/dev/null 2>&1 || true
POST
chmod 755 "$pkg/DEBIAN/postinst"
mkdir -p "$out"
dpkg-deb --build --root-owner-group "$pkg" "$out/zia_${ver}_amd64.deb"
