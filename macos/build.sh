#!/bin/bash
# Builds build/Tonic Metal.app: the menu bar app with the tonic-metal server inside.
#   macos/build.sh        # the .app
#   macos/build.sh dmg    # also build/Tonic-Metal-<version>.dmg (for releases)
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${VERSION:-$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)}"
APP="build/Tonic Metal.app"

cargo build --release ${CARGO_CONFIG_PATCH:+--config "$CARGO_CONFIG_PATCH"}
swift build -c release --package-path macos

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$(swift build -c release --package-path macos --show-bin-path)/TonicMetalBar" "$APP/Contents/MacOS/"
cp target/release/tonic-metal "$APP/Contents/MacOS/"

# App icon from the SVG logo.
ICONSET="build/AppIcon.iconset"
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -s format png img/logo.svg -z $s $s --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -s format png img/logo.svg -z $((s * 2)) $((s * 2)) --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
rm -rf "$ICONSET"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Tonic Metal</string>
  <key>CFBundleDisplayName</key><string>Tonic Metal</string>
  <key>CFBundleIdentifier</key><string>io.github.gatisr.tonic-metal</string>
  <key>CFBundleExecutable</key><string>TonicMetalBar</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleLocalizations</key><array><string>en</string><string>lv</string></array>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSUIElement</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict>
</plist>
EOF

# Ad-hoc signature (Apple Silicon refuses unsigned code); the inner binary first.
codesign --force --sign - "$APP/Contents/MacOS/tonic-metal"
codesign --force --sign - "$APP"
echo "-> $APP"

if [[ "${1:-}" == dmg ]]; then
  DMG="build/Tonic-Metal-$VERSION.dmg"
  STAGE="build/dmg"
  rm -rf "$STAGE" "$DMG" && mkdir -p "$STAGE"
  cp -R "$APP" "$STAGE/"
  ln -s /Applications "$STAGE/Applications"
  hdiutil create -quiet -volname "Tonic Metal" -srcfolder "$STAGE" -format UDZO "$DMG"
  rm -rf "$STAGE"
  echo "-> $DMG"
fi
