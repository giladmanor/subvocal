#!/usr/bin/env bash
# Build the Subvocal app, install it on the phone over USB, and push the model.
#
# Usage:
#   android/deploy.sh                 build, install, and push the newest exported model
#   android/deploy.sh --model FILE    push this ggml model file (and model.json from its folder)
#   android/deploy.sh --no-model      build and install only
#   android/deploy.sh --build-only    build the APK only (no phone necessary)
#   android/deploy.sh --llm FILE      also push this GGUF file as the LLM of the correction (v4)
#
# Make the model first with: .venv/bin/python -m subvocal.export_ggml --speaker <name> --run <run>
# The LLM is pushed only with --llm. The push is skipped if the phone has the same file (MD5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ANDROID_DIR="$ROOT/android"
PKG="ai.subvocal.app"
REMOTE_DIR="/sdcard/Android/data/$PKG/files/models"
REMOTE_NAME="whisper.bin"
SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
ADB="$SDK/platform-tools/adb"
[ -x "$ADB" ] || ADB="$(command -v adb || true)"

if [ -z "${JAVA_HOME:-}" ]; then
  if /usr/libexec/java_home -v 17 >/dev/null 2>&1; then
    JAVA_HOME="$(/usr/libexec/java_home -v 17)"
  elif [ -d /opt/homebrew/opt/openjdk@17 ]; then
    JAVA_HOME=/opt/homebrew/opt/openjdk@17
  fi
  export JAVA_HOME
fi

MODEL=""
LLM=""
PUSH_MODEL=1
INSTALL=1
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --no-model) PUSH_MODEL=0; shift ;;
    --build-only) INSTALL=0; PUSH_MODEL=0; shift ;;
    --llm) LLM="$2"; shift 2 ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# 1. The source of whisper.cpp and llama.cpp, and the SDK location.
"$ANDROID_DIR/tools/fetch_whisper_cpp.sh"
"$ANDROID_DIR/tools/fetch_llama_cpp.sh"
if [ -n "$LLM" ] && [ ! -f "$LLM" ]; then
  echo "The LLM file $LLM does not exist." >&2
  exit 2
fi
[ -f "$ANDROID_DIR/local.properties" ] || echo "sdk.dir=$SDK" > "$ANDROID_DIR/local.properties"

# 2. The phone. Do this before the build, so that a missing phone fails fast.
if [ "$INSTALL" = 1 ]; then
  [ -n "$ADB" ] || { echo "adb is not available. Install platform-tools with sdkmanager." >&2; exit 1; }
  state="$("$ADB" get-state 2>&1 || true)"
  if [ "$state" != "device" ]; then
    echo "No authorized phone. adb says: $state" >&2
    echo "Connect the phone with USB, turn on USB debugging, and accept the key on the phone." >&2
    "$ADB" devices -l >&2
    exit 1
  fi
  echo "Phone: $("$ADB" shell getprop ro.product.manufacturer) $("$ADB" shell getprop ro.product.model)," \
       "Android $("$ADB" shell getprop ro.build.version.release), SoC $("$ADB" shell getprop ro.soc.model)"
fi

# 3. The APK.
(cd "$ANDROID_DIR" && ./gradlew --quiet assembleDebug)
APK="$ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"
echo "APK: $APK ($(du -h "$APK" | cut -f1))"
[ "$INSTALL" = 1 ] || exit 0

# 4. Install. The -r flag keeps the data of the app (and the model) on the phone.
"$ADB" install -r "$APK"

# 5. The model.
if [ "$PUSH_MODEL" = 1 ]; then
  if [ -z "$MODEL" ]; then
    MODEL="$(ls -t "$ROOT"/data/models/*/*/ggml/ggml-model-q8_0.bin "$ROOT"/data/models/base-ggml/ggml-model-q8_0.bin 2>/dev/null | head -1 || true)"
  fi
  if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    echo "No model file. Make it with: .venv/bin/python -m subvocal.export_ggml --speaker <name> --run <run>" >&2
    exit 1
  fi
  size="$(stat -f %z "$MODEL" 2>/dev/null || stat -c %s "$MODEL")"
  remote="$REMOTE_DIR/$REMOTE_NAME"
  private="files/models/$REMOTE_NAME"
  # Compare the MD5 checksum. Two q8_0 models of the same architecture have the same size.
  want="$(md5 -q "$MODEL" 2>/dev/null || md5sum "$MODEL" | cut -d' ' -f1)"
  have=""
  for f in "$remote" "$private"; do
    [ -n "$have" ] || have="$("$ADB" shell run-as "$PKG" md5sum "$f" 2>/dev/null | cut -d' ' -f1 | tr -d '\r' || true)"
  done
  if [ "$have" = "$want" ]; then
    echo "The phone has the same model (MD5 $want). Skip the push."
  else
    # Start the app one time, so that the app (not adb) makes the models folder.
    "$ADB" shell am start -n "$PKG/.MainActivity" >/dev/null
    sleep 3
    echo "Push $MODEL ($((size / 1000000)) MB) to $remote"
    pushed=0
    if "$ADB" push "$MODEL" "$remote.tmp" && "$ADB" shell mv "$remote.tmp" "$remote"; then
      # Make sure that the app can read the file. run-as works because the APK is a debug build.
      if "$ADB" shell run-as "$PKG" ls "$remote" >/dev/null 2>&1; then
        pushed=1
        "$ADB" shell run-as "$PKG" rm -f "$private"
      else
        "$ADB" shell rm -f "$remote"
      fi
    fi
    if [ "$pushed" = 0 ]; then
      # Some phones do not let adb write in Android/data, or the app cannot read the file.
      # Then copy the file into the private folder of the app.
      echo "The push to Android/data did not work. Use the private folder of the app."
      "$ADB" push "$MODEL" "/data/local/tmp/$REMOTE_NAME"
      "$ADB" shell run-as "$PKG" mkdir -p files/models
      "$ADB" shell run-as "$PKG" cp "/data/local/tmp/$REMOTE_NAME" "$private"
      "$ADB" shell rm "/data/local/tmp/$REMOTE_NAME"
    fi
  fi

  # The metadata file (subvocal/eval_ggml.py writes it). It goes into the folder of the model.
  # A model without model.json uses the full window. Thus remove an old file.
  if "$ADB" shell run-as "$PKG" ls "$remote" >/dev/null 2>&1; then
    dir="$REMOTE_DIR"
  else
    dir="files/models"
  fi
  meta="$(dirname "$MODEL")/model.json"
  "$ADB" shell run-as "$PKG" rm -f "$REMOTE_DIR/model.json" "files/models/model.json" 2>/dev/null || true
  "$ADB" shell rm -f "$REMOTE_DIR/model.json" 2>/dev/null || true
  if [ -f "$meta" ]; then
    echo "Push $meta"
    if [ "$dir" = "$REMOTE_DIR" ]; then
      "$ADB" push "$meta" "$REMOTE_DIR/model.json" >/dev/null
    else
      "$ADB" push "$meta" /data/local/tmp/model.json >/dev/null
      "$ADB" shell run-as "$PKG" cp /data/local/tmp/model.json files/models/model.json
      "$ADB" shell rm /data/local/tmp/model.json
    fi
  else
    echo "No model.json next to the model. The app uses the full window."
  fi
fi

# 6. The LLM of the correction (only with --llm). The same method as the Whisper model:
#    compare the MD5, push to Android/data, or copy into the private folder of the app.
if [ -n "$LLM" ]; then
  LLM_NAME="llm.gguf"
  remote="$REMOTE_DIR/$LLM_NAME"
  private="files/models/$LLM_NAME"
  size="$(stat -f %z "$LLM" 2>/dev/null || stat -c %s "$LLM")"
  echo "Compute the MD5 of $LLM"
  want="$(md5 -q "$LLM" 2>/dev/null || md5sum "$LLM" | cut -d' ' -f1)"
  have=""
  for f in "$remote" "$private"; do
    [ -n "$have" ] || have="$("$ADB" shell run-as "$PKG" md5sum "$f" 2>/dev/null | cut -d' ' -f1 | tr -d '\r' || true)"
  done
  if [ "$have" = "$want" ]; then
    echo "The phone has the same LLM (MD5 $want). Skip the push."
  else
    "$ADB" shell am start -n "$PKG/.MainActivity" >/dev/null
    sleep 3
    echo "Push $LLM ($((size / 1000000)) MB) to $remote"
    pushed=0
    if "$ADB" push "$LLM" "$remote.tmp" && "$ADB" shell mv "$remote.tmp" "$remote"; then
      if "$ADB" shell run-as "$PKG" ls "$remote" >/dev/null 2>&1; then
        pushed=1
        "$ADB" shell run-as "$PKG" rm -f "$private"
      else
        "$ADB" shell rm -f "$remote"
      fi
    fi
    if [ "$pushed" = 0 ]; then
      echo "The push to Android/data did not work. Use the private folder of the app."
      "$ADB" push "$LLM" "/data/local/tmp/$LLM_NAME"
      "$ADB" shell run-as "$PKG" mkdir -p files/models
      "$ADB" shell run-as "$PKG" cp "/data/local/tmp/$LLM_NAME" "$private"
      "$ADB" shell rm "/data/local/tmp/$LLM_NAME"
    fi
  fi
fi

# 7. Start the app again, so that it loads the new model.
"$ADB" shell am force-stop "$PKG"
"$ADB" shell am start -n "$PKG/.MainActivity" >/dev/null
echo "Done. To see the timings: $ADB logcat -s Subvocal SubvocalJNI SubvocalLLM"
