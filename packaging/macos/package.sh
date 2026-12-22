#!/bin/bash
# Builds RePixel for a Mac's processor and packages it for download:
#
#   packaging/macos/package.sh                               this Mac's processor
#   REPIXEL_MAC_ARCH=x86_64 packaging/macos/package.sh       Intel Macs (also from an Apple-silicon Mac)
#   REPIXEL_MAC_ARCH=arm64 packaging/macos/package.sh        Apple silicon (also from an Intel Mac)
#   REPIXEL_MAC_ARCH=universal packaging/macos/package.sh    one app for both, joined with lipo
#
# makes, in dist/release/ (or $DIST), where every system's packages go:
#   RePixel.app                        the app itself (what goes in Applications)
#   RePixel-<version>-<arch>.dmg       a disk image holding RePixel.app and a link to Applications
#
# Each processor is built for itself: an Intel Mac runs the models without Apple silicon's Metal routes (Candle on the
# processor with Accelerate, Burn with WGSL shaders; docs/hardware-support.md), so a universal app holds two different
# builds, not one build twice. Building for the other processor needs its Rust target, which the script adds with
# rustup. Set REPIXEL_CLI=1 to put repixel-cli in the app too (Contents/MacOS/repixel-cli).
#
# The app is signed ad hoc (no Apple account needed), so people who download it confirm it once in
# System Settings → Privacy & Security → Open Anyway. With an Apple Developer ID certificate in the
# keychain, REPIXEL_SIGN_IDENTITY="Developer ID Application: Name (TEAMID)" signs with it instead, ready to
# be notarised (notarising is not done here).
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

name="RePixel"
executable="repixel"
bundle_id="io.github.juansebsol.repixel"
identity="${REPIXEL_SIGN_IDENTITY:--}"

pkgid="$(cargo pkgid -p repixel)"
version="${pkgid##*[#@]}"
arch="${REPIXEL_MAC_ARCH:-$(uname -m)}"
case "$arch" in
  x86_64 | intel) arch="x86_64"; triples=(x86_64-apple-darwin) ;;
  arm64 | aarch64) arch="arm64"; triples=(aarch64-apple-darwin) ;;
  universal) triples=(aarch64-apple-darwin x86_64-apple-darwin) ;;
  *) echo "error: REPIXEL_MAC_ARCH is x86_64, arm64 or universal, not $arch" >&2; exit 2 ;;
esac
executables=("$executable")
if [ "${REPIXEL_CLI:-0}" = "1" ]; then
  executables+=("repixel-cli")
fi
# The oldest macOS the programs are linked for, the same as LSMinimumSystemVersion below.
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
dist="${DIST:-$root/dist/release}"
app="$dist/$name.app"
dmg="$dist/$name-$version-$arch.dmg"
stage="$dist/dmg"

echo "Building $name $version for ${arch}…"
installed_targets="$(rustup target list --installed 2>/dev/null || true)"
packages=()
for program in "${executables[@]}"; do
  packages+=(-p "$program")
done
for triple in "${triples[@]}"; do
  if ! grep -qx "$triple" <<<"$installed_targets"; then
    rustup target add "$triple"
  fi
  cargo build --release --locked --target "$triple" "${packages[@]}"
done

rm -rf "$app" "$dmg" "$stage"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
for program in "${executables[@]}"; do
  if [ "${#triples[@]}" -eq 1 ]; then
    cp "target/${triples[0]}/release/$program" "$app/Contents/MacOS/$program"
  else
    lipo -create -output "$app/Contents/MacOS/$program" \
      "target/aarch64-apple-darwin/release/$program" "target/x86_64-apple-darwin/release/$program"
  fi
done
# What each program was built for, as macOS reads it ("x86_64", "arm64" or both).
lipo -archs "$app/Contents/MacOS/$executable"

# The icon: every size macOS asks for, from the 1024 px icon (`cargo xtask icon` makes it from a picture).
iconset="$dist/$name.iconset"
rm -rf "$iconset"
mkdir -p "$iconset"
for size in 16 32 128 256 512; do
  sips -s format png -z "$size" "$size" assets/app-icon/repixel-1024.png --out "$iconset/icon_${size}x${size}.png" >/dev/null
  double=$((size * 2))
  sips -s format png -z "$double" "$double" assets/app-icon/repixel-1024.png --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/$name.icns"
rm -rf "$iconset"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$name</string>
  <key>CFBundleDisplayName</key><string>$name</string>
  <key>CFBundleIdentifier</key><string>$bundle_id</string>
  <key>CFBundleExecutable</key><string>$executable</string>
  <key>CFBundleIconFile</key><string>$name</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>LSMinimumSystemVersion</key><string>$MACOSX_DEPLOYMENT_TARGET</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>MIT OR Apache-2.0</string>
</dict>
</plist>
PLIST
plutil -lint -s "$app/Contents/Info.plist"

# The CLI inside the bundle is signed first, as code nested in an app must be.
for program in "${executables[@]}"; do
  if [ "$program" != "$executable" ]; then
    if [ "$identity" = "-" ]; then
      codesign --force --sign - "$app/Contents/MacOS/$program"
    else
      codesign --force --sign "$identity" --options runtime --timestamp "$app/Contents/MacOS/$program"
    fi
  fi
done
if [ "$identity" = "-" ]; then
  codesign --force --sign - "$app"
else
  codesign --force --sign "$identity" --options runtime --timestamp "$app"
fi
codesign --verify --strict "$app"

mkdir -p "$stage"
ditto "$app" "$stage/$name.app"
ln -s /Applications "$stage/Applications"
# `diskutil image` replaces `hdiutil create` on newer macOS; older systems only have the latter, and macOS 15 has a
# `diskutil image` without --volumeName, so it is used only where its help lists that option.
diskutil_help="$(diskutil image create from --help 2>&1 || true)"
if [[ "$diskutil_help" == *--volumeName* ]]; then
  diskutil image create from --format UDZO --volumeName "$name" "$stage" "$dmg" >/dev/null
else
  # hdiutil sometimes fails with "Resource busy" while the system scans the new image (often on CI Macs), so it is
  # tried a few times, with its errors shown.
  made=""
  for attempt in 1 2 3 4 5; do
    if hdiutil create -volname "$name" -srcfolder "$stage" -format UDZO -ov "$dmg"; then
      made=1
      break
    fi
    echo "hdiutil create failed (attempt $attempt of 5); trying again" >&2
    sleep $((attempt * 5))
  done
  if [ -z "$made" ]; then
    echo "error: hdiutil could not make $dmg" >&2
    exit 1
  fi
fi
rm -rf "$stage"
if [ "$identity" != "-" ]; then
  codesign --force --sign "$identity" --timestamp "$dmg"
fi

printf '\nMade %s\n' "$dmg"
