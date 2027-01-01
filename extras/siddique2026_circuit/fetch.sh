#!/usr/bin/env bash
# Fetch the SkyWater 130 nm device models (Apache-2.0) the circuit runs on: two archives of one pinned open_pdks
# release, checked by SHA-256, unpacked outside this repository. Prints the folder to use as SKY130_PDK.
set -euo pipefail
release=f6eeac7dad085ffcc829ccfd721f7b4ce39edcf7   # published 2026-07-14
base=https://github.com/fossi-foundation/ciel-releases/releases/download/sky130-$release
dir=${PDK_HOME:-$HOME/.local/share/pdk}/sky130-$release
mkdir -p "$dir" && cd "$dir"
if [ ! -f sky130A/.complete ]; then
  for f in sky130_fd_pr common; do [ -f $f.tar.zst ] || { curl -fsSL -o $f.part "$base/$f.tar.zst" && mv $f.part $f.tar.zst; }; done
  sha256sum --quiet -c - >&2 <<'S' || { echo "wrong checksum: deleted the archives, run this again" >&2; rm -f sky130_fd_pr.tar.zst common.tar.zst; exit 1; }
66a83db0a46d0d2d20d823d11e5167ea0b811c2ee4374e0e5f1efb49e7e85fac  sky130_fd_pr.tar.zst
5c7b29ca868346b3c6669db5251000f583f51372af66d56d895bf99e2fe7bc9f  common.tar.zst
S
  for f in sky130_fd_pr common; do tar --zstd -xf $f.tar.zst sky130A; done
  touch sky130A/.complete
fi
echo "$dir/sky130A"
