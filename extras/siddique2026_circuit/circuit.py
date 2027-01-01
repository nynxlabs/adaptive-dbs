"""The SiLIF-DBS neuron of Siddique, Orłowski, Zhang & An 2026 (arXiv 2607.05453) as a transistor circuit:
Fig. 1's wiring, Table I's sizes and Table II's biases, on SkyWater 130 nm models in ngspice.

    M1  nfet  VMEM  - GND,   gate VLEAK      leak
    M2  nfet  VMEM  - GND,   gate VREFN      reset
    M3  nfet  VDD   - VCOMP, gate VMEM       source follower
    M4  nfet  VCOMP - GND,   gate VTH        its current sink
    M5/M6     inverter VCOMP -> N1           INV1
    M8/M9     inverter N1 -> SOUT            INV2
    M10 pfet  SOUT  - VREFN, gate N1         charges the refractory node while SOUT is high
    M7  nfet  VREFN - GND,   gate VRF        discharges it

Body connections, layout, load, corner, temperature and the input current are our choices, made before
simulating: each is a field of `Setup`. Units: V, A, F, s, um, C.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

PDK_RELEASE = "f6eeac7dad085ffcc829ccfd721f7b4ce39edcf7"
CORNERS = ("tt", "ss", "ff", "sf", "fs")
# Table I: device -> (type, W um, L um)
SIZES = {"M1": ("nfet", 1.20, 0.50), "M2": ("nfet", 1.20, 0.50), "M3": ("nfet", 1.20, 0.15), "M4": ("nfet", 1.20, 0.15),
         "M5": ("pfet", 0.60, 0.15), "M6": ("nfet", 0.60, 0.15), "M7": ("nfet", 0.50, 0.15), "M8": ("pfet", 1.20, 0.25),
         "M9": ("nfet", 1.20, 0.25), "M10": ("pfet", 0.55, 0.15)}
# Our reading of Fig. 1: device -> (drain, gate, source). M10's source is SOUT, the end it charges VREFN from.
WIRING = {"M1": ("vmem", "vleak", "0"), "M2": ("vmem", "vrefn", "0"), "M3": ("vdd3", "vmem", "vcomp"),
          "M4": ("vcomp", "vth", "0"), "M5": ("n1", "vcomp", "vdd5"), "M6": ("n1", "vcomp", "0"),
          "M7": ("vrefn", "vrf", "0"), "M8": ("sout", "n1", "vdd8"), "M9": ("sout", "n1", "0"),
          "M10": ("vrefn", "n1", "sout")}
DIFFUSION_UM = 0.29   # drain and source length of a one-finger device: a layout convention, our choice


@dataclass(frozen=True)
class Setup:
    """One simulation. Defaults: Table II's values, else our choice."""

    v_rf: float = 0.26            # Fig. 2 caption
    i_syn: float = 10e-9          # Table II, I_base; our choice for the circuit runs
    v_dd: float = 1.8
    v_th: float = 0.5
    v_leak: float = 0.4
    c_mem: float = 1.0e-12
    c_rf: float = 1.0e-12
    corner: str = "tt"
    temp_c: float = 27.0
    m3_body: str = "0"            # or "vcomp"
    m10_body: str = "vdd"         # or "sout"
    diffusion_um: float = DIFFUSION_UM
    c_load: float = 0.0
    gmin: float = 1e-15
    t_stop: float = 0.5
    max_step: float = 1e-6        # pulses can be 0.5 us short: a 10 us step misses them
    reltol: float = 1e-5

    def __post_init__(self):
        if self.corner not in CORNERS:
            raise ValueError(f"corner is one of {CORNERS}")
        # numpy numbers print as "np.float64(...)", which ngspice can't read
        for f in fields(self):
            if f.type == "float":
                object.__setattr__(self, f.name, float(getattr(self, f.name)))


def pdk_dir() -> Path:
    """The unpacked sky130A folder: $SKY130_PDK, else where fetch.sh puts it."""
    home = Path(os.environ.get("PDK_HOME", Path.home() / ".local/share/pdk"))
    return Path(os.environ.get("SKY130_PDK", home / f"sky130-{PDK_RELEASE}" / "sky130A"))


def _mos(name: str, s: Setup) -> str:
    kind, w, l = SIZES[name]
    d, g, src = WIRING[name]
    body = {"M3": s.m3_body, "M10": s.m10_body}.get(name, "0" if kind == "nfet" else "vdd")
    a, p = w * s.diffusion_um, 2 * (w + s.diffusion_um) if s.diffusion_um else 0.0
    return (f"X{name} {d} {g} {src} {body} sky130_fd_pr__{kind}_01v8 w={w} l={l} "
            f"ad={a:.4g} as={a:.4g} pd={p:.4g} ps={p:.4g}")


def models(corner: str) -> str:
    """The kit's corner, cut down to the two transistor types used here: the same files its own `.lib` entry loads for
    them, without the other fifty devices. Traces are identical bit for bit (a test checks) and load 50 times faster."""
    kit = pdk_dir() / "libs.tech/ngspice"
    files = re.findall(r'"([^"]*/sky130_fd_pr__[np]fet_01v8__[^"]*)"', (kit / f"corners/{corner}.spice").read_text())
    if len(files) != 4:
        raise RuntimeError(f"expected 4 model files for corner {corner}, found {files}")
    paths = [kit / "parameters/lod.spice", *((kit / "corners" / f).resolve() for f in files)]
    return "\n".join([".option scale=1.0u", ".param mc_mm_switch=0", ".param mc_pr_switch=0", *(f'.include "{p}"' for p in paths)])


def netlist(s: Setup, analysis: str = "", *, extra: str = "", drop: tuple[str, ...] = (), lib: str | None = None) -> str:
    """The deck without its control block. `drop` leaves lines out by element name (DC checks only); `lib` replaces `models`."""
    lines = {
        "Vdd": f"Vdd vdd 0 {s.v_dd}",
        # 0 V ammeters: the supply current of each branch
        "Vm3": "Vm3 vdd vdd3 0", "Vm5": "Vm5 vdd vdd5 0", "Vm8": "Vm8 vdd vdd8 0",
        "Vleak": f"Vleak vleak 0 {s.v_leak}", "Vth": f"Vth vth 0 {s.v_th}", "Vrf": f"Vrf vrf 0 {s.v_rf}",
        "Isyn": f"Isyn vdd vmem {s.i_syn!r}",
        "Cmem": f"Cmem vmem 0 {s.c_mem!r}", "Crf": f"Crf vrefn 0 {s.c_rf!r}",
        **{m: _mos(m, s) for m in SIZES},
    }
    if s.c_load:
        lines["Cload"] = f"Cload sout 0 {s.c_load!r}"
    body = "\n".join(v for k, v in lines.items() if k not in drop)
    return (f"* SiLIF-DBS neuron, Siddique et al. 2026, Fig. 1 + Tables I-II\n{models(s.corner) if lib is None else lib}\n.temp {s.temp_c}\n"
            f".options gmin={s.gmin!r} reltol={s.reltol!r} abstol=1e-15 vntol=1e-7 chgtol=1e-17\n{body}\n{extra}\n{analysis}\n")


def read_raw(path: Path) -> dict[str, np.ndarray]:
    """An ngspice binary rawfile of real numbers: variable name -> samples."""
    blob = path.read_bytes()
    head, data = blob.split(b"Binary:\n", 1)
    text = head.decode().splitlines()
    n_var = int(next(x for x in text if x.startswith("No. Variables:")).split(":")[1])
    n_pt = int(next(x for x in text if x.startswith("No. Points:")).split(":")[1])
    start = text.index("Variables:") + 1
    names = [x.split()[1].lower() for x in text[start:start + n_var]]
    table = np.frombuffer(data, dtype="<f8", count=n_var * n_pt).reshape(n_pt, n_var)
    return dict(zip(names, table.T.copy()))


def run_deck(deck: str, analysis: str, save: str, timeout_s: float = 900.0) -> dict[str, np.ndarray]:
    """Run one analysis in a fresh folder and return the saved vectors. Raises if ngspice didn't finish it."""
    with tempfile.TemporaryDirectory(prefix="silif-") as d:
        cwd = Path(d)
        (cwd / ".spiceinit").write_text("set ngbehavior=hsa\nset skywaterpdk\nset ng_nomodcheck\nset num_threads=1\n")
        (cwd / "deck.spice").write_text(f"{deck}\n.control\nsave {save}\n{analysis}\nwrite out.raw\nquit\n.endc\n.end\n")
        p = subprocess.run(["ngspice", "-b", "deck.spice"], cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
        log = p.stdout + p.stderr
        if not (cwd / "out.raw").exists() or "aborted" in log or "singular" in log.lower():
            raise RuntimeError("ngspice failed:\n" + log[-3000:])
        return read_raw(cwd / "out.raw")


SAVE = "v(vmem) v(vcomp) v(n1) v(sout) v(vrefn) i(vm3) i(vm5) i(vm8) i(vdd)"


def transient(s: Setup) -> dict[str, np.ndarray]:
    """VMEM, VCOMP, N1, SOUT, VREFN and the three supply branch currents from a start at VMEM = VREFN = 0."""
    out = run_deck(netlist(s, extra=".ic v(vmem)=0 v(vrefn)=0"), f"tran 1u {s.t_stop!r} 0 {s.max_step!r} uic", SAVE)
    if out["time"][-1] < 0.999 * s.t_stop:
        raise RuntimeError(f"stopped at {out['time'][-1]} s of {s.t_stop} s")
    return out


def describe(s: Setup) -> dict:
    return {**asdict(s), "sizes_um": {k: list(v) for k, v in SIZES.items()}, "pdk": f"open_pdks {PDK_RELEASE}"}
