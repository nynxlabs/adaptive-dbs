# extras/siddique2026_circuit

> **in progress. a difference here may well be ours, not the paper's.**

**Parts of a circuit that we're still working on.** It's the artificial neuron of Siddique, Orłowski, Zhang & An (2026,
[arXiv 2607.05453](https://arxiv.org/abs/2607.05453)) as ten transistors, in simulation. The
[controller](../../controllers/parkinsons/siddique2026/README.md) uses the software version of the same neuron, and doesn't need this one.

**State: built, not compared with the paper yet.** Our build doesn't fire steadily yet, and all nine of our checks need that, so none of them has a score.

It's in our own code and words, from the arXiv version: our reading of the wiring in Fig. 1, the sizes of Table I and the values of Table II. It runs on
[SkyWater's open 130 nm transistor models](https://github.com/google/skywater-pdk) (Apache-2.0) in [ngspice](https://ngspice.sourceforge.io), a free
circuit simulator.

## Where it stands

With a tuning voltage (`v_rf`) of 0.26 V and a steady input of 10 nA:

| | Paper | Ours |
| --- | --- | --- |
| Firing | 150 Hz | a burst for about 13 ms, then rest, so no rate yet |
| Length of a pulse | 20 µs | 0.6 µs for the first one |

At 0.20 V it does the same, for about 31 ms. At both voltages it ends at the same level with a time step 5 times finer. We've run other
settings too, and those results aren't here yet.

## What you can use it for now

The netlist and the tools around it work on their own: change a transistor, a voltage, the temperature or the chip's corner (how fast or slow the
factory's transistors came out), and measure the firing rate, the pulse length, the power, and how far the traces are from the software version.

**Check your time step.** Pulses can be as short as 0.5 µs, and `measure` doesn't warn you when the step is too long. The default is 1 µs (our first
runs used 10 µs, which was too long). When you change a setting, run it again with a smaller `max_step`.

```bash
sudo apt-get install -y ngspice                                  # we built it with version 42
bash extras/siddique2026_circuit/run.sh                          # fetches the models (about 110 MB, outside this repository), then runs
uv run pytest -q extras/siddique2026_circuit/tests               # those that simulate skip without ngspice and the models
```

| File | What it does |
| --- | --- |
| `circuit.py` | the netlist (`WIRING`, `SIZES`, `Setup`) and the call to ngspice |
| `measure.py` | rate, pulse length, power, and the distance from the software version |
| `study.py` | the planned runs in order. It stops after the first step, and says why, if the neuron doesn't fire steadily at 0.26 V |
| `panel.py` | the pawtrace entry for the nine checks |
| `fetch.sh` | downloads one fixed release of the models and checks it |

## What we chose

We didn't find these in the paper. We set them before the first run, except for the last row: after the first run we made it
stricter, so a burst that dies out has no rate. The first four and the temperature and corner are fields of `Setup`.

| | Our choice |
| --- | --- |
| Input current | 10 nA, steady, from an ideal source |
| Where each transistor's body connects | ground for the n-type, the supply for the p-type |
| Drain and source areas | 0.29 µm long |
| Load on the output | none |
| Corner and temperature | typical, 27 °C |
| Capacitors, bias voltages | ideal |
| What counts as steady firing | at least 5 pulses, intervals equal within 1%, and an output that swings over 80% of the supply |
