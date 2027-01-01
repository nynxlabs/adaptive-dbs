# SPDX-License-Identifier: GPL-3.0-only
# Copyright (c) 2026 nynxlabs LLC
"""Run by test_bias_schedule.py in the model's own environment (Python 3.8, NEURON): one passive cell with an IClamp,
driven through stepper.run_in_pieces on the script's own run_until pattern. argv: a JSON file of
{name: [[t_ms, nA], ...]}, an output .npz. Writes the current injected during every 0.01 ms step."""
import json
import sys
from pathlib import Path

import numpy as np
from neuron import h

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stepper  # noqa: E402

h.load_file("stdrun.hoc")

DT, SS, END = 0.01, 6000.0, 38020.0


class State:
    """What run_in_pieces uses of PyNN's simulator state, run_until as in the authors' overlay."""
    default_maxstep, tstop = 10.0, 0.0

    def __init__(self):
        self.parallel_context = h.ParallelContext()

    t = property(lambda self: h.t)

    def _update_current_sources(self, tstop):
        pass

    _pre_run = lambda self: None  # noqa: E731

    def run_until(self, tstop, run_from_steady_state=False):
        self.parallel_context.set_maxstep(self.default_maxstep)
        if tstop > self.t:
            self.parallel_context.psolve(tstop)


out = {}
for name, schedule in json.loads(Path(sys.argv[1]).read_text()).items():
    sec = h.Section(name="soma")
    sec.insert("pas")
    clamp = h.IClamp(sec(0.5))
    clamp.delay, clamp.dur, clamp.amp = 0, 1e12, schedule[0][1]
    rec = h.Vector().record(clamp._ref_i)
    h.dt = DT
    h.cvode_active(0)
    h.finitialize(-65)
    state, log = State(), []

    def switch(t):
        clamp.amp = stepper.scheduled(schedule, h.t if t is None else t, DT)
        if t is not None:
            log.append((t, h.t))
    stepper.run_in_pieces(state, schedule, DT, switch)
    state.run_until(SS + DT, run_from_steady_state=True)
    for k in range(1501):
        state.run_until(SS + 2020.0 + 20.0 * k - DT)
    out["i_" + name], out["log_" + name] = np.array(rec)[1 + round(SS / DT):], np.array(log)   # from the steady state on ([0] is finitialize)
    rec = clamp = sec = None
np.savez(sys.argv[2], **out)
