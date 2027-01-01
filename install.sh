#!/bin/sh
# Build libafmfnode.so in this folder. Needs: git gcc python3 glslang-tools libvulkan-dev (see README.md).
set -eu
cd "$(dirname "$0")"
for tool in git gcc python3; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
command -v glslangValidator >/dev/null || command -v glslang >/dev/null || { echo "missing: glslang-tools" >&2; exit 1; }

COMMIT=$(sed -n 's/^AFMF_COMMIT = "\(.*\)"/\1/p' build_bridge.py)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --quiet https://github.com/serialexperimentslainnnn/afmf-linux.git "$tmp/afmf"
git -C "$tmp/afmf" checkout --quiet "$COMMIT"
python3 build_bridge.py --afmf-src "$tmp/afmf" --out .
echo "Done. Restart ComfyUI."
