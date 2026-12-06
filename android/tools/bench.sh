#!/usr/bin/env bash
# Measure whisper.cpp on the phone, without the app.
#
# Usage:
#   android/tools/bench.sh [THREADS] [WAV] [AUDIO_CTX]
#
# The script builds whisper-bench and whisper-cli for arm64 with the NDK, with the same flags as
# the app. It copies them and the model to /data/local/tmp on the phone, and runs them.
# If you give a WAV file (16 kHz mono), whisper-cli also transcribes it, with greedy decoding
# like the app. AUDIO_CTX sets the encoder window (default 0 = the full window). For the short
# window of the app, use: .venv/bin/python -c "from subvocal.short_window import audio_ctx; print(audio_ctx(N))"
# with N = the number of samples of the WAV file.
# Set MODEL_FILE to select the model (default: the newest exported q8_0 model in data/models/).
# Caution: the script writes only to /data/local/tmp on the phone. It does not change other data.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
NDK="$SDK/ndk/27.2.12479018"
CMAKE="$SDK/cmake/3.22.1/bin/cmake"
NINJA="$SDK/cmake/3.22.1/bin/ninja"
ADB="$SDK/platform-tools/adb"
SRC="$ROOT/android/third_party/whisper.cpp"
OUT="$ROOT/android/build/bench-arm64"
MODEL="/data/local/tmp/bench-model.bin"
MODEL_FILE="${MODEL_FILE:-$(ls -t "$ROOT"/data/models/*/*/ggml/ggml-model-q8_0.bin 2>/dev/null | head -1 || true)}"
[ -f "$MODEL_FILE" ] || { echo "No model file. Set MODEL_FILE." >&2; exit 1; }
THREADS="${1:-4}"
WAV="${2:-}"
AUDIO_CTX="${3:-0}"

"$ROOT/android/tools/fetch_whisper_cpp.sh" >/dev/null
"$CMAKE" -S "$SRC" -B "$OUT" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DWHISPER_BUILD_TESTS=OFF -DWHISPER_SDL2=OFF >/dev/null
"$CMAKE" --build "$OUT" --target whisper-bench whisper-cli -j >/dev/null
echo "Built: $OUT/bin/whisper-bench, $OUT/bin/whisper-cli"

[ "$("$ADB" get-state 2>&1 || true)" = "device" ] || { echo "No authorized phone. Stop." >&2; exit 1; }
"$ADB" push "$OUT/bin/whisper-bench" "$OUT/bin/whisper-cli" /data/local/tmp/ >/dev/null
"$ADB" shell chmod 755 /data/local/tmp/whisper-bench /data/local/tmp/whisper-cli
echo "Push the model $MODEL_FILE"
"$ADB" push "$MODEL_FILE" "$MODEL" >/dev/null
trap '"$ADB" shell rm -f "$MODEL" /data/local/tmp/bench.wav' EXIT
echo "Phone: $("$ADB" shell getprop ro.product.model), SoC $("$ADB" shell getprop ro.soc.model)"
"$ADB" shell grep MemTotal /proc/meminfo
"$ADB" shell /data/local/tmp/whisper-bench -m "$MODEL" -t "$THREADS" -fa
if [ -n "$WAV" ]; then
  "$ADB" push "$WAV" /data/local/tmp/bench.wav >/dev/null
  "$ADB" shell /data/local/tmp/whisper-cli -m "$MODEL" -t "$THREADS" -fa -bs 1 -ac "$AUDIO_CTX" -l he -nt -f /data/local/tmp/bench.wav
fi
