#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
# The varying-beta NEURON check (varying_beta_neuron.py), up to 3 runs at a time, from a committed tree:
#   bash extras/fleming2020/varying_beta_neuron.sh
# Rerun the same command to resume. It judges nothing.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/../.."
. extras/fleming2020/twin/parity/limit.sh
D=runs/varying-beta/neuron; mkdir -p "$D"
if [ "${1:-}" = --task ]; then
  name=$2-s$3
  limit 20h uv run --quiet python -u -m extras.fleming2020.varying_beta_neuron run --task "$2" --seed "$3" >> "$D/$name.log" 2>&1
  rc=$?; echo "$(date -Is) $name rc=$rc: $(tail -1 "$D/$name.log" | cut -c1-200)"; [ $rc = 0 ] && touch "$D/$name.ok"; exit 0
fi
if [ -n "$(git status --porcelain -- adapters controllers extras)" ]; then echo "uncommitted code; commit first"; exit 2; fi
rm -f "$D"/*.ok
tasks="dual_lif 0
dual_lif 1
self_tuning 0
off 0
off 1
self_tuning 1
onoff_lif 0
onoff_lif 1
off_mid 0
off_mid 1"
echo "$(date -Is) start $(git rev-parse --short HEAD), $(wc -l <<<"$tasks") runs"
xargs -P 3 -L 1 bash "$PWD/extras/fleming2020/varying_beta_neuron.sh" --task <<<"$tasks"
n=$(ls "$D"/*.ok 2>/dev/null | wc -l); echo "$(date -Is) $n of $(wc -l <<<"$tasks") finished"
[ "$n" = "$(wc -l <<<"$tasks")" ]
