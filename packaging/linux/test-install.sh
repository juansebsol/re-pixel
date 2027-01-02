#!/usr/bin/env bash
# Checks the packages package.sh made on this machine as people would use them:
#   - the .deb: installed with apt (which fetches what it depends on); the installed repixel-cli runs (--version,
#     commands) and the menu entry, icon and description are in place; then removed, with nothing of it left;
#   - the .rpm: the same on Fedora, in a container (docker or podman), with dnf;
#   - the .tar.gz: unpacked, and its repixel-cli runs;
#   - the .AppImage: its repixel-cli runs without installing, here with FUSE and without it, and on Fedora in a container,
#     which has no FUSE; the starter's licence texts are inside, and its source is beside it. Update tools can find the
#     next one: its update information names this processor's files, and the .zsync beside it was made from it. No update
#     is run.
# It does not open the window: that needs a desktop. CI runs it on every package it builds. It needs sudo for apt, and
# docker or podman for Fedora.
#
#   packaging/linux/test-install.sh [DIST]
set -euo pipefail

dist="$(cd "${1:-${DIST:-dist/release}}" && pwd)"
app_id="io.github.juansebsol.repixel"
installed=(
  /usr/bin/repixel
  /usr/bin/repixel-cli
  "/usr/share/applications/$app_id.desktop"
  "/usr/share/icons/hicolor/256x256/apps/$app_id.png"
  "/usr/share/metainfo/$app_id.metainfo.xml"
)

# The one file in $dist matching the pattern $1.
one() {
  local matches=("$dist"/$1)
  if [[ ${#matches[@]} != 1 || ! -f "${matches[0]}" ]]; then
    echo "error: expected one $1 in $dist" >&2
    exit 1
  fi
  echo "${matches[0]}"
}
deb="$(one '*.deb')"
rpm="$(one '*.rpm')"
tarball="$(one '*.tar.gz')"
appimage="$(one '*.AppImage')"

echo "==> $(basename "$deb"): install, run, remove"
sudo apt-get install -y --no-install-recommends "$deb"
repixel-cli --version
repixel-cli commands >/dev/null
for path in "${installed[@]}"; do
  [[ -e "$path" ]] || { echo "error: the .deb did not install $path" >&2; exit 1; }
done
sudo apt-get remove -y repixel
for path in "${installed[@]}"; do
  [[ ! -e "$path" ]] || { echo "error: $path is left after the .deb is removed" >&2; exit 1; }
done

echo "==> $(basename "$rpm"): install, run, remove on Fedora"
engine="$(command -v docker || command -v podman || true)"
[[ -n "$engine" ]] || { echo "error: the .rpm is tested in a Fedora container, and neither docker nor podman is installed" >&2; exit 1; }
"$engine" run --rm -v "$dist:/dist:ro" -e RPM="/dist/$(basename "$rpm")" -e INSTALLED="${installed[*]}" \
  registry.fedoraproject.org/fedora:latest bash -euc '
    dnf install -y --setopt=install_weak_deps=False "$RPM" >/dev/null
    repixel-cli --version
    repixel-cli commands >/dev/null
    for path in $INSTALLED; do [[ -e "$path" ]] || { echo "error: the .rpm did not install $path" >&2; exit 1; }; done
    dnf remove -y repixel >/dev/null
    for path in $INSTALLED; do [[ ! -e "$path" ]] || { echo "error: $path is left after the .rpm is removed" >&2; exit 1; }; done
  '

echo "==> $(basename "$tarball"): unpack, run"
unpacked="$(mktemp -d)"
tar -xzf "$tarball" -C "$unpacked"
programs=("$unpacked"/*/bin/repixel-cli)
"${programs[0]}" --version
[[ -f "$(dirname "${programs[0]}")/../share/applications/$app_id.desktop" ]] || { echo "error: the .tar.gz has no menu entry" >&2; exit 1; }
rm -rf "$unpacked"

echo "==> $(basename "$appimage"): run here with FUSE and without, and on Fedora"
command -v fusermount3 >/dev/null || command -v fusermount >/dev/null || sudo apt-get install -y --no-install-recommends fuse3
scratch="$(mktemp -d)"
# Without FUSE the starter stops with an error, so these two have used it.
"$appimage" --cli --version
ln -s "$appimage" "$scratch/repixel-cli"
"$scratch/repixel-cli" commands >/dev/null
"$appimage" --appimage-extract-and-run --cli --version
"$engine" run --rm -v "$dist:/dist:ro" -e APPIMAGE_EXTRACT_AND_RUN=1 -e APP="/dist/$(basename "$appimage")" \
  registry.fedoraproject.org/fedora:latest bash -euc '"$APP" --cli --version; "$APP" --cli commands >/dev/null'
(cd "$scratch" && "$appimage" --appimage-extract >/dev/null)
for path in AppRun "$app_id.desktop" "$app_id.png" usr/share/doc/repixel/appimage-starter/{NOTICE,LGPL-2.1}.txt; do
  [[ -s "$scratch/squashfs-root/$path" ]] || { echo "error: the AppImage has no $path" >&2; exit 1; }
done
version="$("$appimage" --cli --version)"
for line in "X-AppImage-Version=${version##* }" "X-AppImage-Arch=$(uname -m)"; do
  grep -qxF "$line" "$scratch/squashfs-root/$app_id.desktop" || { echo "error: the AppImage's menu entry has no $line" >&2; exit 1; }
done
rm -rf "$scratch"
# package.sh writes the source once, on x86_64. Listed first, since grep -q would cut tar off while it writes.
if [[ "$appimage" = *-x86_64.AppImage ]]; then
  source_files="$(tar -tf "$(one '*-appimage-runtime-source.tar')")"
  grep -q '/fuse-.*\.tar' <<<"$source_files" || { echo "error: the starter's source has no libfuse" >&2; exit 1; }
fi

echo "==> $(basename "$appimage"): can be updated"
file="$(basename "$appimage")"
zsync="$(one '*.AppImage.zsync')"
update_information="$("$appimage" --appimage-updateinformation)"
if [[ "$update_information" != "gh-releases-zsync|juansebsol|re-pixel|latest|"*"-$(uname -m).AppImage.zsync" ]]; then
  echo "error: the AppImage's update information is not for RePixel's releases on $(uname -m): $update_information" >&2
  exit 1
fi
# The last field is the pattern update tools compare with the names of a release's files.
# shellcheck disable=SC2053
if [[ "$(basename "$zsync")" != ${update_information##*|} ]]; then
  echo "error: update tools would not find $(basename "$zsync") with ${update_information##*|}" >&2
  exit 1
fi
# The text at the start of the .zsync, up to its first empty line, says which file it was made from and where that is.
header="$(sed '/^$/q' "$zsync")"
for line in "Filename: $file" "URL: $file" "Length: $(stat -c %s "$appimage")" "SHA-1: $(sha1sum <"$appimage" | cut -d ' ' -f 1)"; do
  grep -qxF "$line" <<<"$header" || { echo "error: $(basename "$zsync") does not fit $file: it has no line $line" >&2; exit 1; }
done

echo "==> every package ran, and the installed ones were removed"
