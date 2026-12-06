#!/usr/bin/env bash
# Get the whisper.cpp source at a fixed version into android/third_party/whisper.cpp.
# Git does not include this folder (see .gitignore). The app build and
# subvocal/export_ggml.py use it.
set -euo pipefail

TAG="v1.9.6"
COMMIT="96ec4d9823e9d0211944172da35f9f29134af990"
DIR="$(cd "$(dirname "$0")/.." && pwd)/third_party/whisper.cpp"

if [ -d "$DIR/.git" ]; then
  have="$(git -C "$DIR" rev-parse HEAD)"
  if [ "$have" = "$COMMIT" ]; then
    echo "whisper.cpp $TAG is in $DIR"
    exit 0
  fi
  echo "whisper.cpp in $DIR is at $have, not at $COMMIT ($TAG)." >&2
  echo "Remove the folder and run this script again." >&2
  exit 1
fi

mkdir -p "$(dirname "$DIR")"
git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/whisper.cpp "$DIR"
have="$(git -C "$DIR" rev-parse HEAD)"
if [ "$have" != "$COMMIT" ]; then
  echo "The tag $TAG points to $have, not to $COMMIT. Stop." >&2
  exit 1
fi
echo "whisper.cpp $TAG is in $DIR"
