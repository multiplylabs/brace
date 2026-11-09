#!/usr/bin/env bash
set -euo pipefail
BRACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRACE_DEPLOY_PYTHON="${BRACE_DEPLOY_PYTHON:-python3}"
cd "${BRACE_ROOT}"
exec "${BRACE_DEPLOY_PYTHON}" -m brace_deploy.record "$@"
