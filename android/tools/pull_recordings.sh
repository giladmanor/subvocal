#!/usr/bin/env bash
# Pull the recordings of the training screen ("אימון") from the phone, and make sessions in
# data/user-recordings/. The script does not delete the recordings on the phone. A second run
# imports only the new takes. See docs/android/v3.md.
#
# Usage:
#   android/tools/pull_recordings.sh --speaker <name>              pull and import
#   android/tools/pull_recordings.sh --speaker <name> --dry-run    show the counts only
#   (all options: .venv/bin/python -m subvocal.phone_pull --help)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
exec "$ROOT/.venv/bin/python" -m subvocal.phone_pull "$@"
