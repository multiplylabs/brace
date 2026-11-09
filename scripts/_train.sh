#!/usr/bin/env bash
set -euo pipefail
stage="$1"
shift
brace_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$brace_repo_root"
if [[ -n "${BRACE_PYTHON:-}" ]]; then
    brace_python="$BRACE_PYTHON"
elif [[ -x "$brace_repo_root/.venv/bin/python" ]]; then
    brace_python="$brace_repo_root/.venv/bin/python"
else
    brace_python=python3
fi
exec "$brace_python" -m brace_repro train --stage "$stage" "$@"
