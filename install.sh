#!/bin/bash
# Installs (or updates) the latest Tonic Metal.app into /Applications and opens it.
#   curl -fsSL https://raw.githubusercontent.com/gatisr/tonic-metal/main/install.sh | bash
set -euo pipefail

if [[ "$(uname -m)" != arm64 ]]; then
  echo "Tonic Metal needs an Apple Silicon Mac (CoreML on the GPU / Neural Engine)." >&2
  exit 1
fi

release=$(curl -fsSL https://api.github.com/repos/gatisr/tonic-metal/releases/latest) || {
  echo "Could not reach the GitHub API (offline or rate-limited): try again later." >&2
  exit 1
}
asset() { grep -o "\"browser_download_url\": *\"[^\"]*$1\"" <<<"$release" | head -1 | cut -d'"' -f4 || true; }
url=$(asset '\.zip')
sums=$(asset 'SHA256SUMS\.txt')
if [[ -z "$url" || -z "$sums" ]]; then
  echo "No release found at https://github.com/gatisr/tonic-metal/releases" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
zip="${url##*/}"
echo "Downloading $url"
curl -fL --progress-bar "$url" -o "$tmp/$zip"
curl -fsSL "$sums" -o "$tmp/SHA256SUMS.txt"
(cd "$tmp" && grep " $zip\$" SHA256SUMS.txt | shasum -a 256 -c -)
ditto -x -k "$tmp/$zip" "$tmp"
if [[ ! -d "$tmp/Tonic Metal.app" ]]; then
  echo "$zip has no Tonic Metal.app" >&2
  exit 1
fi

# Quitting the app stops the server it started (up to 5 s); the new version starts it again.
if pgrep -xq TonicMetalBar; then
  osascript -e 'quit app "Tonic Metal"' || true
  for _ in $(seq 1 50); do pgrep -xq TonicMetalBar || break; sleep 0.2; done
  if pgrep -xq TonicMetalBar; then
    echo "Tonic Metal did not quit: quit it from the menu bar and run this again." >&2
    exit 1
  fi
fi
# Copy first, then swap: a failed copy leaves the old app in place.
new="/Applications/.Tonic Metal.app.new"
rm -rf "$new"
ditto "$tmp/Tonic Metal.app" "$new"
rm -rf "/Applications/Tonic Metal.app"
mv "$new" "/Applications/Tonic Metal.app"
# Ad-hoc signed, not notarized: without this a browser download would be blocked by Gatekeeper.
xattr -dr com.apple.quarantine "/Applications/Tonic Metal.app" 2>/dev/null || true
open "/Applications/Tonic Metal.app"
echo "Installed /Applications/Tonic Metal.app — look for the waveform icon in the menu bar."
