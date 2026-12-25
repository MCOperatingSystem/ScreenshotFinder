#!/usr/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds ScreenshotFinder's package for this system from this code, for the MCOS Store's
# "Build from source" (see mcos-build.json). Same steps as .github/workflows/build.yml,
# with the solver built by the local Rust toolchain.
# Needs MCOS_SYSTEM (rpm, deb or pacman), MCOS_VERSION and MCOS_OUT.
set -euo pipefail
root=$(cd "$(dirname -- "$0")/.." && pwd)
version=${MCOS_VERSION:?} out=${MCOS_OUT:?}
case ${MCOS_SYSTEM:?} in
    pacman) format=archlinux ;;
    rpm | deb) format=$MCOS_SYSTEM ;;
    *) echo "unknown system: $MCOS_SYSTEM" >&2; exit 2 ;;
esac
mkdir -p "$out"
# Downloads with curl, or with Python where curl isn't installed (this app needs Python anyway).
fetch() {  # fetch URL FILE
    if command -v curl >/dev/null; then
        curl -fsSL -o "$2" "$1"
    else
        python3 -c 'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "$1" "$2"
    fi
}
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$root"

# wgpu (graphics card search) needs Rust 1.87 or newer; Debian 13 ships 1.85. An older
# toolchain gets a private, temporary one from rustup for this build only.
need=1.87
have=$(rustc --version 2>/dev/null | awk '{print $2}' || true)
if [[ -z $have || $(printf '%s\n%s\n' "$need" "$have" | sort -V | head -n1) != "$need" ]]; then
    echo "Rust ${have:-missing} is older than $need: using a temporary rustup toolchain"
    export RUSTUP_HOME=$work/rustup CARGO_HOME=$work/cargo
    # rustup-init itself (sh.rustup.rs would need curl or wget for this step)
    fetch "https://static.rust-lang.org/rustup/dist/$(uname -m)-unknown-linux-gnu/rustup-init" "$work/rustup-init"
    chmod +x "$work/rustup-init"
    "$work/rustup-init" -y --profile minimal --no-modify-path --default-toolchain stable
    export PATH=$CARGO_HOME/bin:$PATH
fi
(cd core && cargo build --release --locked)
packaging/install.sh "$work/pkgroot" core/target/release/screenshotfinder-solve

# nfpm makes the package (the same pinned version as CI), checked against its release checksums.
nfpm_version=2.43.0
case $(uname -m) in
    x86_64) nfpm_arch=x86_64 PKG_ARCH=amd64 ;;
    aarch64) nfpm_arch=arm64 PKG_ARCH=arm64 ;;
    *) echo "no package for $(uname -m)" >&2; exit 1 ;;
esac
export PKG_ARCH
nfpm_file=nfpm_${nfpm_version}_Linux_$nfpm_arch.tar.gz
base=https://github.com/goreleaser/nfpm/releases/download/v$nfpm_version
fetch "$base/$nfpm_file" "$work/$nfpm_file"
fetch "$base/checksums.txt" "$work/checksums.txt"
(cd "$work" && grep " $nfpm_file\$" checksums.txt | sha256sum -c -)
tar -xzf "$work/$nfpm_file" -C "$work" nfpm

# nfpm.yaml takes the files from ./pkgroot.
sed "s|src: ./pkgroot/usr/|src: $work/pkgroot/usr/|" packaging/nfpm.yaml > "$work/nfpm.yaml"
VERSION=$version "$work/nfpm" package -f "$work/nfpm.yaml" -p "$format" -t "$out/"
ls -l "$out"
