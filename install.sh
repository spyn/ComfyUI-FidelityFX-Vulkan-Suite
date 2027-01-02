#!/bin/sh
# Build libffxvk.so in this folder. Needs: git gcc python3 glslang-tools libvulkan-dev (see README.md).
set -eu
cd "$(dirname "$0")"
for tool in git gcc python3; do
    command -v "$tool" >/dev/null || { echo "missing: $tool" >&2; exit 1; }
done
command -v glslangValidator >/dev/null || command -v glslang >/dev/null || { echo "missing: glslang-tools" >&2; exit 1; }

pinned() { sed -n "s/^$1 = \"\([0-9a-f]*\)\".*/\1/p" build_ffxvk.py; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --quiet https://github.com/serialexperimentslainnnn/afmf-linux.git "$tmp/afmf"
git -C "$tmp/afmf" checkout --quiet "$(pinned AFMF_COMMIT)"
git clone --quiet --filter=blob:none --no-checkout --depth 1 --branch v1.1.4 \
    https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git "$tmp/ffx"
git -C "$tmp/ffx" sparse-checkout set sdk/include sdk/src/backends/vk/shaders
git -C "$tmp/ffx" checkout --quiet
[ "$(git -C "$tmp/ffx" rev-parse HEAD)" = "$(pinned FFX_COMMIT)" ] || { echo "unexpected FidelityFX-SDK commit" >&2; exit 1; }
python3 build_ffxvk.py --afmf-src "$tmp/afmf" --ffx-src "$tmp/ffx"
echo "Done. Restart ComfyUI."
