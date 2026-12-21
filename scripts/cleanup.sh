#!/bin/sh
# Remove build junk that piles up. Safe: only caches and build outputs, never sources or weights.
set -u
echo "before:"; du -sh ~/.cargo/registry ~/.cargo/git ~/.rustup/toolchains 2>/dev/null
rm -rf ~/.cargo/registry/src/* 2>/dev/null           # unpacked crate sources (re-extracted on demand)
find_targets() { git -C "$1" ls-files -o --directory 2>/dev/null | rg '(^|/)target/$' ; }
for d in "$(dirname "$0")/.."; do for t in $(find_targets "$d"); do echo "rm $d/$t"; rm -rf "$d/$t"; done; done
command -v mbx >/dev/null && mbx gc 2>/dev/null || true
echo "after:"; du -sh ~/.cargo/registry ~/.cargo/git ~/.rustup/toolchains 2>/dev/null
