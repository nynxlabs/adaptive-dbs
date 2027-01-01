#!/usr/bin/env bash
# Everything, from a clean checkout: fetch the kit if needed, then the planned runs. Needs ngspice (built with 42) and uv.
#   bash extras/siddique2026_circuit/run.sh [out folder]
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v ngspice >/dev/null || { echo "ngspice is missing: sudo apt-get install -y ngspice" >&2; exit 1; }
SKY130_PDK=$(bash extras/siddique2026_circuit/fetch.sh)
export SKY130_PDK
exec uv run --quiet python -m extras.siddique2026_circuit.study "${@:-runs/siddique2026/circuit}"
