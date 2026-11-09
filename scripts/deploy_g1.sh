#!/usr/bin/env bash
# Run only on the operator's deployment host after simulation and hardware bring-up.
set -euo pipefail
BRACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRACE_DEPLOY_PYTHON="${BRACE_DEPLOY_PYTHON:-python3}"
cd "${BRACE_ROOT}"
exec "${BRACE_DEPLOY_PYTHON}" -m brace_deploy -c g1_protomotions_force_track_real "$@"
