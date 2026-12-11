#!/usr/bin/env bash
# Build whisper.cpp's `whisper-server` for push-to-talk speech-to-text.
# whisper.cpp ships no macOS CLI binaries, so mac/linux build from source.
# Windows uses fetch-whisper-release.ps1.
#
# Output:
#   bin/<os>-<arch>/whisper/whisper-server
#
# The binary is linked statically and kept in its own whisper/ directory so
# its ggml copy never clashes with the libggml* that llama-server ships.
#
# Honors:
#   WHISPER_CPP_TAG = v1.9.6 by default
#   WHISPER_ACCEL   = metal | cpu   (default: metal on Apple Silicon, else cpu)
#   WHISPER_OUT_DIR = override output directory
#   MINICPM_MACOSX_DEPLOYMENT_TARGET = 14.0 by default on macOS

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

cyan()  { printf "\033[36m%s\033[0m\n" "$*"; }
red()   { printf "\033[31m%s\033[0m\n" "$*" >&2; }
green() { printf "\033[32m%s\033[0m\n" "$*"; }

TAG="${WHISPER_CPP_TAG:-v1.9.6}"

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)  TARGET="mac-arm64";   ACCEL="${WHISPER_ACCEL:-metal}" ;;
  Darwin-x86_64) TARGET="mac-x64";     ACCEL="${WHISPER_ACCEL:-cpu}" ;;
  Linux-x86_64)  TARGET="linux-x64";   ACCEL="${WHISPER_ACCEL:-cpu}" ;;
  Linux-aarch64) TARGET="linux-arm64"; ACCEL="${WHISPER_ACCEL:-cpu}" ;;
  *)
    red "Unsupported host: $(uname -s) $(uname -m). Windows uses fetch-whisper-release.ps1."
    exit 1
    ;;
esac

for tool in git cmake; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    red "$tool is required to build whisper-server."
    exit 1
  fi
done

OUT="${WHISPER_OUT_DIR:-$ROOT/bin/$TARGET/whisper}"
TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

CMAKE_FLAGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=OFF
  -DWHISPER_BUILD_TESTS=OFF
  -DWHISPER_BUILD_EXAMPLES=ON
  -DWHISPER_SDL2=OFF
  -DGGML_NATIVE=OFF
)
if [[ "$TARGET" == mac-* ]]; then
  CMAKE_FLAGS+=(-DCMAKE_OSX_DEPLOYMENT_TARGET="${MINICPM_MACOSX_DEPLOYMENT_TARGET:-14.0}")
fi
if [[ "$ACCEL" == "metal" ]]; then
  CMAKE_FLAGS+=(-DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON)
else
  CMAKE_FLAGS+=(-DGGML_METAL=OFF)
fi

cyan "==> Clone whisper.cpp ${TAG}"
git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/whisper.cpp "$TMP/whisper.cpp"

cyan "==> Build whisper-server (${TARGET}, ${ACCEL})"
cmake -S "$TMP/whisper.cpp" -B "$TMP/build" "${CMAKE_FLAGS[@]}"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
cmake --build "$TMP/build" --config Release --target whisper-server -j "$JOBS"

SERVER="$(find "$TMP/build" -type f -name whisper-server -perm -u+x | head -1 || true)"
if [[ -z "$SERVER" ]]; then
  red "whisper-server was not produced by the build."
  exit 1
fi

mkdir -p "$OUT"
cp "$SERVER" "$OUT/whisper-server"
chmod +x "$OUT/whisper-server"
green "==> OK -> $OUT/whisper-server"
