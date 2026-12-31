"""pawtrace panel entries for Weerasinghe et al. 2019 (`fn(config, seed) -> series`).

curves       response curves of the full population against the reduced model (Fig. 2, Fig. 4)
correlation  ARC against the PRC's negative gradient for random phase responses (Fig. 7)
fraction     a pulse that reaches only some of the oscillators (Fig. 14)
negfreq      power at negative frequencies in single oscillators (S1 Appendix, Fig. 2)

Only `curves` for Fig. 4 and `correlation` have scores so far (plants/essential_tremor/weerasinghe2019/README.md).
The paper's Figs. 5 and 9-12 aren't here: they need values from a cited paper and patient recordings.
"""
from __future__ import annotations

import numpy as np

from plants.essential_tremor.weerasinghe2019.model import TWO_PI, Kuramoto, pulse_response, snapshots
from plants.essential_tremor.weerasinghe2019.params import CURVES_FIG7, RHO_FIG7, S1_RANGES
from plants.essential_tremor.weerasinghe2019.response import (
    Fourier,
    amplitude_response,
    arc_prc_correlation,
    coupling_for,
    phase_response,
)


def _table(feats: dict) -> dict:
    return {"x": list(feats), "y": [float(v) for v in feats.values()], "kind": "table"}


def _curve(x, y) -> dict:
    return {"x": [float(v) for v in x], "y": [float(v) for v in y], "kind": "curve"}


def _fourier(z: dict) -> Fourier:
    return Fourier(float(z.get("a0", 0.0)), tuple(map(float, z.get("a", ()))), tuple(map(float, z.get("b", ()))))


def _states(config: dict, seed: int, rhos) -> tuple[np.ndarray, np.ndarray]:
    """The phase grid, and each settled population's state as it passes every phase on it."""
    phases = TWO_PI * np.arange(int(config["n_phases"])) / int(config["n_phases"])
    net = Kuramoto(coupling_for(rhos), n=int(config["n"]), dt=float(config["dt"]), seed=seed,
                   frequencies=config["frequencies"], start=config["start"])
    net.settle(float(config["settle_s"]))
    return phases, snapshots(net, phases)


def _off_deg(phase: float, target: float) -> float:
    return abs((np.degrees(phase - target) + 180) % 360 - 180)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _name(rho: float) -> str:
    return f"{round(100 * rho):02d}"


def curves(config: dict, seed: int) -> dict:
    """Per amplitude: the simulated curves, their size, and their distance from Eq. 26-27 at the set amplitude
    (gated) and at the one the finite population really had."""
    z, intensity, rhos = _fourier(config["z"]), float(config["intensity"]), config["rho"]
    phases, states = _states(config, seed, rhos)
    out, feats, worst = {}, {}, {"arc": 0.0, "prc": 0.0, "rho": 0.0}
    for set_rho, theta in zip(rhos, states):
        rho, psi, arc, prc = pulse_response(theta, z, intensity, float(config["dt"]))
        name = _name(set_rho)
        for kind, curve, equation in (("arc", arc, amplitude_response), ("prc", prc, phase_response)):
            theory, at_actual = equation(set_rho, psi, z, intensity), equation(rho, psi, z, intensity)
            out[f"{kind}_{name}"], out[f"{kind}_{name}_theory"] = _curve(phases, curve), _curve(phases, theory)
            feats[f"{kind}_size_{name}"] = _rms(curve) / intensity
            feats[f"{kind}_error_{name}"] = _rms(curve - theory) / _rms(theory)
            feats[f"{kind}_error_at_actual_rho_{name}"] = _rms(curve - at_actual) / _rms(at_actual)     # not gated
            worst[kind] = max(worst[kind], feats[f"{kind}_error_{name}"])
        feats[f"rho_{name}"] = rho.mean()
        worst["rho"] = max(worst["rho"], abs(rho.mean() - set_rho))
        feats[f"min_phase_off_{name}"] = _off_deg(psi[np.argmin(arc)], np.pi)
    names = [_name(r) for r in rhos]
    for low, high in zip(names, names[1:]):
        for kind in ("arc", "prc"):
            feats[f"{kind}_{low}_over_{high}"] = feats[f"{kind}_size_{low}"] / feats[f"{kind}_size_{high}"]
    feats |= {f"worst_{kind}_error": v for kind, v in worst.items()}
    feats["worst_min_phase_off"] = max(feats[f"min_phase_off_{n}"] for n in names)
    return out | {"features": _table(feats)}


def random_z(rng: np.random.Generator, harmonics: int) -> Fourier:
    """`harmonics` of the first four, picked at random; those coefficients and a0 from N(0, 1)."""
    picked = rng.choice(4, harmonics, replace=False)
    a, b = np.zeros(4), np.zeros(4)
    a[picked], b[picked] = rng.standard_normal(harmonics), rng.standard_normal(harmonics)
    return Fourier(float(rng.standard_normal()), tuple(a), tuple(b))


def correlation(config: dict, seed: int) -> dict:
    """For 1 to 4 harmonics: the correlation of the rho-averaged curves, simulated and from Eq. 26-27."""
    rhos, dt, intensity = np.asarray(config.get("rho", RHO_FIG7), float), float(config["dt"]), float(config["intensity"])
    phases, states = _states(config, seed, rhos)
    rng = np.random.default_rng([seed, 7])
    out, feats = {}, {}
    grid = np.broadcast_to(phases, (len(rhos), len(phases)))
    for harmonics in (1, 2, 3, 4):
        sim, theory = [], []
        for _ in range(int(config.get("curves", CURVES_FIG7))):
            z = random_z(rng, harmonics)
            _, _, arc, prc = pulse_response(states, z, intensity, dt)
            sim.append(arc_prc_correlation(arc.mean(0), prc.mean(0), phases))
            theory.append(arc_prc_correlation(amplitude_response(rhos[:, None], grid, z, intensity).mean(0),
                                              phase_response(rhos[:, None], grid, z, intensity).mean(0), phases))
        out[f"r_{harmonics}"], out[f"r_{harmonics}_theory"] = _curve(range(len(sim)), sim), _curve(range(len(sim)), theory)
        feats |= {f"median_{harmonics}": np.median(sim), f"min_{harmonics}": np.min(sim),
                  f"median_{harmonics}_theory": np.median(theory)}
    feats["lowest_median"] = min(feats[f"median_{h}"] for h in (1, 2, 3, 4))
    feats["drop_1_to_4"] = feats["median_1"] - feats["median_4"]
    feats["worst_median_off_theory"] = max(abs(feats[f"median_{h}"] - feats[f"median_{h}_theory"]) for h in (1, 2, 3, 4))
    return out | {"features": _table(feats)}


def fraction(config: dict, seed: int) -> dict:
    """Curves with half the oscillators stimulated, and the correlation for every fraction and amplitude."""
    z, intensity, dt, rhos = _fourier(config["z"]), float(config["intensity"]), float(config["dt"]), config["rho"]
    phases, states = _states(config, seed, rhos)
    out, feats = {}, {}
    for rho, theta in zip(rhos, states):
        name, r = _name(rho), []
        for f in config["fractions"]:
            _, psi, arc, prc = pulse_response(theta, z, intensity, dt, f)
            r.append(arc_prc_correlation(arc, prc, phases))
            feats[f"r_{name}_f{round(100 * f):03d}"] = r[-1]
            if f == 0.5:
                out[f"arc_{name}"], out[f"prc_{name}"] = _curve(phases, arc), _curve(phases, prc)
                feats[f"min_phase_deg_{name}"] = np.degrees(psi[np.argmin(arc)])
                feats[f"min_off_270_{name}"] = _off_deg(psi[np.argmin(arc)], 1.5 * np.pi)
                feats[f"min_to_prc_max_{name}"] = _off_deg(psi[np.argmin(arc)], psi[np.argmax(prc)])
        out[f"r_{name}"] = _curve(config["fractions"], r)
    low, high = _name(rhos[0]), _name(rhos[-1])
    feats["shift_with_synchrony"] = feats[f"min_to_prc_max_{low}"] - feats[f"min_to_prc_max_{high}"]
    feats["weakening_half"] = feats[f"r_{high}_f100"] - feats[f"r_{high}_f050"]
    feats["weakening_synchrony"] = feats[f"r_{low}_f050"] - feats[f"r_{high}_f050"]
    return out | {"features": _table(feats)}


def negfreq(config: dict, seed: int) -> dict:
    """Each trial draws k, omega0, gamma and sigma from S1's Table 1; the share of each oscillator's power in
    exp(i theta) at negative frequencies, averaged over oscillators."""
    trials, batch, dt = int(config["trials"]), int(config["batch"]), float(config["dt"])
    every = round(float(config["sample_s"]) / dt)
    samples = round(float(config["seconds"]) / (every * dt))
    k_scale = TWO_PI if config["k_units"] == "hz" else 1.0
    rng, share = np.random.default_rng([seed, 1]), []
    for start in range(0, trials, batch):
        size = min(batch, trials - start)
        draw = {name: rng.uniform(*limits, size) for name, limits in S1_RANGES.items()}
        net = Kuramoto(k_scale * draw["k"], n=int(config["n"]), omega0=TWO_PI * draw["omega0_hz"], dt=dt,
                       gamma=TWO_PI * draw["gamma_hz"], noise=draw["sigma"], frequencies="normal", start="random",
                       seed=int(rng.integers(2**63)))
        record = np.empty((size, net.n, samples), np.complex64)
        for i in range(samples):
            record[:, :, i] = np.exp(1j * net.theta)
            for _ in range(every):
                net.step()
        power = np.abs(np.fft.fft(record, axis=-1)) ** 2
        negative = np.fft.fftfreq(samples) < 0
        share.append((power[..., negative].sum(-1) / power.sum(-1)).mean(-1))
    share = np.concatenate(share)
    feats = {"median": np.median(share), "p90": np.quantile(share, 0.9), "max": share.max(),
             "trials_under_1pct": np.mean(share < 0.01), "trials_under_5pct": np.mean(share < 0.05)}
    return {"share": _curve(range(trials), np.sort(share)), "features": _table(feats)}
