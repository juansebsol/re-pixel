#!/usr/bin/env bash
# Builds RePixel for this Linux machine's processor (x86_64 or aarch64) and packages it for download:
#
#   packaging/linux/package.sh [--skip-build]
#
# makes, in dist/release/ (or $DIST), where every system's packages go:
#   RePixel-<version>-linux-<arch>.tar.gz   the programs with their menu entry and icons, to unpack anywhere
#   RePixel-<version>-linux-<arch>.deb      for Debian, Ubuntu, Mint and others
#   RePixel-<version>-linux-<arch>.rpm      for Fedora, openSUSE, RHEL and others
#   RePixel-<version>-linux-<arch>.AppImage one file that runs without installing
#   RePixel-<version>-linux-<arch>.AppImage.zsync   what update tools read to download only the changed parts of a new
#                                           AppImage; it goes on every release beside its AppImage
#   RePixel-<version>-appimage-runtime-source.tar   (on x86_64 only, for both processors) the source of the program that
#                                           starts the AppImage; its licence asks for it wherever the AppImage is offered
#
# Needs cargo, readelf and objdump (binutils), curl, and nfpm (MIT, https://nfpm.goreleaser.com) for the .deb and the
# .rpm. For the AppImage it downloads the AppImage project's tool and starter, at fixed versions with checked sums.
# Build on an old distribution (CI: Ubuntu 22.04, glibc 2.35) so the programs run there and on anything newer; the
# script stops if they need a newer glibc than the packages say. desktop-file-validate (desktop-file-utils) and
# appstreamcli (appstream) check the menu entry and the software-centre description when they are installed.
# --skip-build packages what target/release already holds.
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
here="$root/packaging/linux"
cd "$root"

skip_build=0
case "${1:-}" in
  "") ;;
  --skip-build) skip_build=1 ;;
  *) echo "usage: packaging/linux/package.sh [--skip-build]" >&2; exit 2 ;;
esac

name="RePixel"
app_id="io.github.juansebsol.repixel"
pkgid="$(cargo pkgid -p repixel)"
version="${pkgid##*[#@]}"
# The software-centre description dates the release by the commit it is built from.
date="$(git log -1 --format=%cs 2>/dev/null || date -u +%F)"
dist="${DIST:-$root/dist/release}"
target="${CARGO_TARGET_DIR:-$root/target}"
bin="$target/release"
# The glibc the packages ask for (nfpm.yaml), and the libraries the programs may link directly; anything else they
# load while running.
glibc_floor="2.35"
allowed_needed='^(libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libpthread\.so\.0|libdl\.so\.2|librt\.so\.1|ld-linux-(x86-64|aarch64)\.so\.[12])$'

case "$(uname -m)" in
  x86_64) arch="x86_64"; nfpm_arch="amd64" ;;
  aarch64 | arm64) arch="aarch64"; nfpm_arch="arm64" ;;
  *) echo "error: RePixel is packaged for x86_64 and aarch64, not $(uname -m)" >&2; exit 2 ;;
esac
base="$name-$version-linux-$arch"

echo "Building $name $version for Linux $arch…"
if [[ "$skip_build" = 0 ]]; then
  cargo build --release --locked -p repixel -p repixel-cli
fi

# What the programs need from the system, checked against what the packages declare.
for tool in readelf objdump strip; do
  command -v "$tool" >/dev/null || { echo "error: $tool is not installed (binutils)" >&2; exit 1; }
done
for program in repixel repixel-cli; do
  while read -r library; do
    if [[ ! "$library" =~ $allowed_needed ]]; then
      echo "error: $program links $library, which nfpm.yaml does not depend on; add it there and to this script" >&2
      exit 1
    fi
  done < <(readelf -d "$bin/$program" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
done
glibc_needed="$(objdump -T "$bin/repixel" "$bin/repixel-cli" | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -n 1)"
if [[ "$(printf '%s\n%s\n' "$glibc_needed" "$glibc_floor" | sort -V | tail -n 1)" != "$glibc_floor" ]]; then
  echo "error: the programs need glibc $glibc_needed, newer than the $glibc_floor the packages ask for; build on Ubuntu 22.04" >&2
  exit 1
fi
echo "The programs need glibc $glibc_needed or newer; the packages ask for $glibc_floor."

# The installed layout, shared by every package.
work="$target/linux-package"
stage="$work/root"
rm -rf "$work"
install -Dm755 "$bin/repixel" "$stage/usr/bin/repixel"
install -Dm755 "$bin/repixel-cli" "$stage/usr/bin/repixel-cli"
strip "$stage/usr/bin/repixel" "$stage/usr/bin/repixel-cli"
install -Dm644 "$here/$app_id.desktop" "$stage/usr/share/applications/$app_id.desktop"
mkdir -p "$stage/usr/share/metainfo" "$stage/usr/share/icons"
sed -e "s/@VERSION@/$version/g" -e "s/@DATE@/$date/g" "$here/$app_id.metainfo.xml.in" >"$stage/usr/share/metainfo/$app_id.metainfo.xml"
cp -R "$root/assets/app-icon/hicolor" "$stage/usr/share/icons/"
install -Dm644 -t "$stage/usr/share/doc/repixel" NOTICE LICENSE-MIT LICENSE-APACHE ATTRIBUTION.md

if command -v desktop-file-validate >/dev/null; then
  desktop-file-validate "$stage/usr/share/applications/$app_id.desktop"
fi
if command -v appstreamcli >/dev/null; then
  appstreamcli validate --no-net --explain "$stage/usr/share/metainfo/$app_id.metainfo.xml"
fi
"$stage/usr/bin/repixel-cli" --version

mkdir -p "$dist"
starter_source="$name-$version-appimage-runtime-source.tar"
rm -f "$dist/$base.tar.gz" "$dist/$base.deb" "$dist/$base.rpm" "$dist/$base.AppImage" "$dist/$base.AppImage.zsync" \
  "$dist/$starter_source"

# The .tar.gz: the same layout without /usr, so bin/repixel runs from wherever it is unpacked.
mkdir -p "$work/tar"
cp -R "$stage/usr" "$work/tar/$base"
tar -C "$work/tar" -czf "$dist/$base.tar.gz" "$base"
echo "wrote $dist/$base.tar.gz"

# The .deb and the .rpm.
command -v nfpm >/dev/null || { echo "error: nfpm is not installed (https://nfpm.goreleaser.com/install/)" >&2; exit 1; }
export VERSION="$version" NFPM_ARCH="$nfpm_arch"
sed "s|\${STAGE}|$stage|g" "$here/nfpm.yaml" >"$work/nfpm.yaml"
for format in deb rpm; do
  nfpm package -f "$work/nfpm.yaml" -p "$format" -t "$dist/$base.$format"
done

# The AppImage: the same files behind the AppImage project's starter, type2-runtime. The starter contains libfuse
# (LGPL-2.1), which docs/decisions/0010-appimage-starter.md allows for this use only. For a newer one, first read what is
# inside it and its licences again, then change these, the source list below and appimage/starter/ together. Without
# --runtime-file, appimagetool would download whichever starter is newest.
appimagetool_version="1.9.1"
starter_version="20251108"
case "$arch" in
  x86_64)
    appimagetool_sha256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
    starter_sha256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"
    ;;
  aarch64)
    appimagetool_sha256="f0837e7448a0c1e4e650a93bb3e85802546e60654ef287576f46c71c126a9158"
    starter_sha256="00cbdfcf917cc6c0ff6d3347d59e0ca1f7f45a6df1a428a0d6d8a78664d87444"
    ;;
esac
downloads="$target/linux-downloads"
mkdir -p "$downloads"

# Downloads $1 as $2 in $downloads, unless it is there, and stops if its SHA-256 is not $3.
fetch() {
  local file="$downloads/$2"
  if [[ -f "$file" ]] && echo "$3  $file" | sha256sum --check --status; then return; fi
  curl --proto '=https' -fsSL --retry 3 --retry-all-errors -o "$file.part" "$1"
  if ! echo "$3  $file.part" | sha256sum --check --status; then
    echo "error: $1 is not the file this script expects: its SHA-256 is not $3" >&2
    exit 1
  fi
  mv "$file.part" "$file"
}

appimagetool="appimagetool-$appimagetool_version-$arch.AppImage"
starter="type2-runtime-$starter_version-$arch"
github="https://github.com"
fetch "$github/AppImage/appimagetool/releases/download/$appimagetool_version/appimagetool-$arch.AppImage" "$appimagetool" "$appimagetool_sha256"
fetch "$github/AppImage/type2-runtime/releases/download/$starter_version/runtime-$arch" "$starter" "$starter_sha256"
chmod +x "$downloads/$appimagetool"

# The starter's notice and licence texts, for the AppImage and for the source beside it.
notices="$work/appimage-starter-$starter_version"
install -Dm644 -t "$notices" "$here"/appimage/starter/*.txt
sed "s/@VERSION@/$version/g" "$here/appimage/starter/NOTICE.txt.in" >"$notices/NOTICE.txt"

appdir="$work/$name.AppDir"
cp -R "$stage" "$appdir"
install -m755 "$here/appimage/AppRun" "$appdir/AppRun"
cp "$stage/usr/share/applications/$app_id.desktop" "$stage/usr/share/icons/hicolor/256x256/apps/$app_id.png" "$appdir/"
ln -s "$app_id.png" "$appdir/.DirIcon"
cp -R "$notices" "$appdir/usr/share/doc/repixel/appimage-starter"
# What AppImage managers read, in the AppImage's menu entry only. appimagetool checks the entry before it packs.
homepage="$github/juansebsol/re-pixel"
cat >>"$appdir/$app_id.desktop" <<KEYS
X-AppImage-Name=$name
X-AppImage-Version=$version
X-AppImage-Arch=$arch
X-AppImage-Homepage=$homepage
X-AppImage-UpdateURL=$homepage
KEYS
# Where update tools look for a newer version: the .zsync for this processor on the latest GitHub release. Every AppImage
# already downloaded keeps this line, so a release whose files have other names, or no .zsync, cannot be found by them.
update_information="gh-releases-zsync|juansebsol|re-pixel|latest|$name-*-linux-$arch.AppImage.zsync"
# appimagetool is an AppImage too: extracting it first lets it run where there is no FUSE, as in CI. It writes the .zsync
# into the current directory with the zsyncmake it carries, and only prints a message if it has none.
zsync="$base.AppImage.zsync"
rm -f "$zsync"
ARCH="$arch" APPIMAGE_EXTRACT_AND_RUN=1 "$downloads/$appimagetool" --no-appstream --runtime-file "$downloads/$starter" \
  --updateinformation "$update_information" "$appdir" "$dist/$base.AppImage"
if [[ ! -s "$zsync" ]]; then
  echo "error: appimagetool did not write $zsync, so nobody could update to this AppImage" >&2
  exit 1
fi
mv "$zsync" "$dist/"

# The starter's source, passed on as it was published. It is the same for both processors, so one build writes it.
if [[ "$arch" = x86_64 ]]; then
  while read -r sha256 file url; do
    fetch "$url" "$file" "$sha256"
    cp "$downloads/$file" "$notices/"
  done <<SOURCES
f5fec23be76e50e2445ed2d018bac49b367490fc483c62c4637e99ec705d27ba type2-runtime-20251108.tar.gz $github/AppImage/type2-runtime/archive/dd6cebedcbddde9c82f89b011e8e1d40b6e43868.tar.gz
70589cfd5e1cff7ccd6ac91c86c01be340b227285c5e200baa284e401eea2ca0 fuse-3.15.0.tar.xz $github/libfuse/libfuse/releases/download/fuse-3.15.0/fuse-3.15.0.tar.xz
db0238c5981dabbd80ee09ae15387f390091668ca060a7bc38047912491443d3 squashfuse-0.5.2.tar.gz $github/vasi/squashfuse/archive/0.5.2.tar.gz
8c29e06cf42aacc1eafc4077ae2ec6c6fcb96a626157e0593d5e82a34fd403c1 zstd-1.5.6.tar.gz $github/facebook/zstd/releases/download/v1.5.6/zstd-1.5.6.tar.gz
9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23 zlib-1.3.1.tar.gz $github/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
0eed39319f139afde8515010ff59baf24de9e47ea316a315398e8027d198202d mimalloc-2.1.7.tar.gz $github/microsoft/mimalloc/archive/v2.1.7/mimalloc-2.1.7.tar.gz
a9a118bbe84d8764da0ea0d28b3ab3fae8477fc7e4085d90102b8596fc7c75e4 musl-1.2.5.tar.gz https://musl.libc.org/releases/musl-1.2.5.tar.gz
SOURCES
  tar -C "$work" -cf "$dist/$starter_source" "$(basename "$notices")"
  echo "wrote $dist/$starter_source"
fi

echo "Done:"
ls -lh "$dist/$name-$version"-*
