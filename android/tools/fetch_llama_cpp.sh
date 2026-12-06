#!/usr/bin/env bash
# Get the llama.cpp source at a fixed version into android/third_party/llama.cpp.
# Git does not include this folder (see .gitignore). The app build uses it for the
# on-device LLM correction (libsubvocal_llm.so). The Mac also uses its convert script
# to make the GGUF file of the model.
set -euo pipefail

TAG="b12924"
COMMIT="c7a9208f7b8da2056694138db5d9778395a559e0"
DIR="$(cd "$(dirname "$0")/.." && pwd)/third_party/llama.cpp"

if [ -d "$DIR/.git" ]; then
  have="$(git -C "$DIR" rev-parse HEAD)"
  if [ "$have" = "$COMMIT" ]; then
    echo "llama.cpp $TAG is in $DIR"
    exit 0
  fi
  echo "llama.cpp in $DIR is at $have, not at $COMMIT ($TAG)." >&2
  echo "Remove the folder and run this script again." >&2
  exit 1
fi

mkdir -p "$(dirname "$DIR")"
git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$DIR"
have="$(git -C "$DIR" rev-parse HEAD)"
if [ "$have" != "$COMMIT" ]; then
  echo "The tag $TAG points to $have, not to $COMMIT. Stop." >&2
  exit 1
fi
echo "llama.cpp $TAG is in $DIR"
