"""Many repeats of the training at once, with JAX (optional: `uv sync --group gpu`; needs Python 3.12).

The same ensembles, pulses, reward and PPO update as adapters/krylov2019.py, with one ensemble and one
pair of networks per repeat, all advanced together. Random numbers differ from the numpy and torch
version, so runs match in distribution, not number for number; tests/test_krylov2019_rl.py compares
the deterministic parts (trajectories, advantages, one update) directly.

    uv run python -m adapters.krylov2019_jax speed --setting bvdp-rect-0.03 --repeats 16
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from controllers.parkinsons.krylov2019 import PpoConfig
from plants.parkinsons.krylov2019.model import draw, initial_state

from .krylov2019 import SETTINGS, Setting, speed_setting

LOG_2PI = math.log(2 * math.pi)


# ---------------------------------------------------------------- ensembles: state (repeats, variables, N)


def _rhs(kind: str, s, cur, eps, c):
    x, y = s[:, 0], s[:, 1]
    drive = cur + eps * x.mean(-1, keepdims=True) + c[:, None]
    if kind == "bvdp":
        return jnp.stack([x - x * x * x / 3 - y + drive, 0.1 * (x - 0.8 * y + 0.7)], 1)
    z = s[:, 2]
    return jnp.stack([3 * x * x - x * x * x + y - z + drive, 1 - 5 * x * x - y, 0.006 * (4 * (x + 1.56) - z)], 1)


def rk4(p, s, cur, c):
    """One integration step; `c` holds one stimulation value per repeat. Returns (state, X)."""
    h = p.dt
    k1 = _rhs(p.kind, s, cur, p.eps, c)
    k2 = _rhs(p.kind, s + h / 2 * k1, cur, p.eps, c)
    k3 = _rhs(p.kind, s + h / 2 * k2, cur, p.eps, c)
    k4 = _rhs(p.kind, s + h * k3, cur, p.eps, c)
    s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s, s[:, 0].mean(-1)


# ---------------------------------------------------------------- networks and update, for one repeat


def init_params(cfg: PpoConfig, key) -> dict:
    orth = jax.nn.initializers.orthogonal
    sizes = (cfg.m, *cfg.hidden, 1)
    out = {"log_std": jnp.asarray(cfg.log_std_init, jnp.float32)}
    for name, last in (("actor", 0.01), ("critic", 1.0)):
        layers = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            key, k = jax.random.split(key)
            gain = last if i == len(sizes) - 2 else math.sqrt(2)
            layers.append((orth(gain)(k, (a, b), jnp.float32), jnp.zeros(b, jnp.float32)))
        out[name] = layers
    return out


def _net(layers, s):
    for w, b in layers[:-1]:
        s = jnp.tanh(s @ w + b)
    w, b = layers[-1]
    return (s @ w + b)[..., 0]


def _loss(params, cfg: PpoConfig, s, a, old_logp, old_value, adv):
    ret = adv + old_value
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    log_std, value = params["log_std"], _net(params["critic"], s)
    logp = -0.5 * ((a - _net(params["actor"], s)) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * LOG_2PI
    ratio = jnp.exp(logp - old_logp)
    policy = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.cliprange, 1 + cfg.cliprange) * adv).mean()
    err = (value - ret) ** 2
    if cfg.clip_value:
        err = jnp.maximum(err, (old_value + jnp.clip(value - old_value, -cfg.cliprange, cfg.cliprange) - ret) ** 2)
    return policy + cfg.vf_coef * 0.5 * err.mean() - cfg.ent_coef * (log_std + 0.5 * (LOG_2PI + 1))


def adam_init(params) -> tuple:
    zero = jax.tree.map(jnp.zeros_like, params)
    return zero, zero, jnp.zeros((), jnp.int32)


def minibatch_step(params, opt, cfg: PpoConfig, batch):
    """One clipped-gradient Adam step."""
    g = jax.grad(_loss)(params, cfg, *batch)
    norm = jnp.sqrt(sum((q * q).sum() for q in jax.tree.leaves(g)))
    g = jax.tree.map(lambda q: q * jnp.minimum(1.0, cfg.max_grad_norm / (norm + 1e-6)), g)
    m, v, t = opt
    t = t + 1
    m = jax.tree.map(lambda m, q: 0.9 * m + 0.1 * q, m, g)
    v = jax.tree.map(lambda v, q: 0.999 * v + 0.001 * q * q, v, g)
    c1, c2 = 1 - 0.9 ** t.astype(jnp.float32), 1 - 0.999 ** t.astype(jnp.float32)
    params = jax.tree.map(
        lambda p, m, v: p - cfg.learning_rate * (m / c1) / (jnp.sqrt(v / c2) + cfg.adam_eps), params, m, v)
    return params, (m, v, t)


def update(params, opt, cfg: PpoConfig, key, data):
    """One rollout's epochs and minibatches."""
    n = cfg.n_steps
    order = jnp.concatenate([jax.random.permutation(k, n) for k in jax.random.split(key, cfg.noptepochs)])

    def step(carry, idx):
        return minibatch_step(*carry, cfg, jax.tree.map(lambda d: d[idx], data)), None

    (params, opt), _ = lax.scan(step, (params, opt), order.reshape(-1, n // cfg.nminibatches))
    return params, opt


def gae(r, v, done, last, gamma, lam):
    """Over axis 0 (time); any further axes are repeats."""
    def back(carry, q):
        run, nxt = carry
        r, v, d = q
        run = r + gamma * nxt * (1 - d) - v + gamma * lam * (1 - d) * run
        return (run, v), run

    return lax.scan(back, (jnp.zeros_like(last), last), (r, v, done), reverse=True)[1]


# ---------------------------------------------------------------- training


class Trainer:
    """`repeats` independent trainings: seeds seed, seed + 1, ... Each has the currents that
    `EnsemblePlant(seed)` draws, so `play` can use the trained networks on the same ensemble."""

    def __init__(self, setting: Setting, cfg: PpoConfig, seeds: list[int], dtype=jnp.float64):
        if dtype == jnp.float64 and not jax.config.jax_enable_x64:
            raise RuntimeError("float64 needs jax_enable_x64")
        self.setting, self.cfg, self.seeds, self.dtype = setting, cfg, seeds, dtype
        self.wave = jnp.asarray(setting.pulse.wave(), dtype)
        self.spin = round(setting.protocol.on / setting.ensemble.dt)
        if self.spin < cfg.m:
            raise ValueError("the spin-up has to fill the window")
        first = [draw(setting.ensemble, np.random.default_rng(s)) for s in seeds]
        self.cur = jnp.asarray(np.stack([c for c, _ in first]), dtype)
        keys = jnp.stack([jax.random.key(s) for s in seeds])
        split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        params = jax.vmap(lambda k: init_params(cfg, k))(split[:, 0])
        ens, window = jax.jit(self.spin_up)(jnp.asarray(np.stack([s for _, s in first]), dtype))
        self.carry = {"ens": ens, "window": window, "tail": jnp.zeros((len(seeds), len(self.wave)), dtype),
                      "t": jnp.zeros((), jnp.int32), "key": split[:, 1], "params": params,
                      "opt": jax.vmap(adam_init)(params)}
        self._run = jax.jit(self._rollouts, static_argnums=1)

    def spin_up(self, ens):
        zero = jnp.zeros(ens.shape[0], self.dtype)
        ens, x = lax.scan(lambda s, _: rk4(self.setting.ensemble, s, self.cur, zero), ens, length=self.spin)
        return ens, x[-self.cfg.m:].T

    def new_start(self, keys):
        """The same distribution as `initial_state`."""
        p = self.setting.ensemble

        def one(k):
            a, b = jax.random.split(k)
            if p.kind == "bvdp":
                return jax.random.uniform(a, (2, p.n), self.dtype, -1.0, 1.0)
            x = jax.random.uniform(a, (p.n,), self.dtype, -1.5, 1.5)
            return jnp.stack([x, 1 - 5 * x * x, jax.random.uniform(b, (p.n,), self.dtype, 2.75, 3.25)])

        return jax.vmap(one)(keys)

    def pulse(self, ens, window, tail, a):
        """One pulse interval. `a`: height per repeat."""
        k, m = self.setting.pulse.interval, len(self.wave)
        c = jnp.zeros((len(a), k + m), self.dtype).at[:, :m].add(tail + a[:, None].astype(self.dtype) * self.wave)
        xs = []
        for i in range(k):
            ens, x = rk4(self.setting.ensemble, ens, self.cur, c[:, i])
            xs.append(x)
        return ens, jnp.concatenate([window, jnp.stack(xs, 1)], 1)[:, -self.cfg.m:], c[:, k:]

    def _decide(self, params, carry, _):
        cfg = self.cfg
        ens, window, tail, t, key = carry
        ks = jax.vmap(lambda k: jax.random.split(k, 3))(key)
        s = window.astype(jnp.float32)
        mean, value = jax.vmap(_net)(params["actor"], s), jax.vmap(_net)(params["critic"], s)
        noise = jax.vmap(lambda k: jax.random.normal(k, (), jnp.float32))(ks[:, 1])
        a = mean + jnp.exp(params["log_std"]) * noise
        logp = -0.5 * noise**2 - params["log_std"] - 0.5 * LOG_2PI
        given = jnp.clip(a, -cfg.amplitude_max, cfg.amplitude_max)
        ens, window, tail = self.pulse(ens, window, tail, given)
        r = cfg.reward(s if cfg.reward_state == "before" else window.astype(jnp.float32), given)
        t = t + 1
        over = t == (cfg.episode_steps or -1)

        def again(_):
            e, w = self.spin_up(self.new_start(ks[:, 2]))
            return e, w, jnp.zeros_like(tail), jnp.zeros_like(t)

        ens, window, tail, t = lax.cond(over, again, lambda q: q, (ens, window, tail, t))
        return (ens, window, tail, t, ks[:, 0]), (s, a, logp, value, r, over.astype(jnp.float32))

    def _rollouts(self, carry, count: int):
        cfg = self.cfg

        def one(c, _):
            env, (s, a, logp, v, r, done) = lax.scan(
                lambda q, u: self._decide(c["params"], q, u),
                (c["ens"], c["window"], c["tail"], c["t"], c["key"]), length=cfg.n_steps)
            ens, window, tail, t, key = env
            last = jax.vmap(_net)(c["params"]["critic"], window.astype(jnp.float32))
            adv = gae(r, v, done, last, cfg.gamma, cfg.lam)
            ks = jax.vmap(lambda k: jax.random.split(k, 2))(key)
            data = jax.tree.map(lambda d: jnp.moveaxis(d, 1, 0), (s, a, logp, v, adv))
            params, opt = jax.vmap(lambda p, o, k, d: update(p, o, cfg, k, d))(c["params"], c["opt"], ks[:, 1], data)
            return {"ens": ens, "window": window, "tail": tail, "t": t, "key": ks[:, 0], "params": params,
                    "opt": opt}, r.mean(0)

        return lax.scan(one, carry, length=count)

    def run(self, rollouts: int) -> np.ndarray:
        """Advance by `rollouts` x n_steps pulses. Returns the mean reward per rollout and repeat."""
        self.carry, r = self._run(self.carry, rollouts)
        return np.asarray(r)

    def save(self, f: Path, rewards: np.ndarray) -> None:
        """Everything the training still needs, in one file, replaced in one go."""
        carry = {**self.carry, "key": jax.random.key_data(self.carry["key"])}
        tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as out:
            np.savez(out, *(np.asarray(q) for q in jax.tree.leaves(carry)), rewards=rewards)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, f)

    def restore(self, f: Path) -> np.ndarray:
        """Continue from a `save` of the same setting, settings and seeds. Returns the rewards so far."""
        like = {**self.carry, "key": jax.random.key_data(self.carry["key"])}
        leaves, tree = jax.tree.flatten(like)
        with np.load(f) as d:
            saved, rewards = [d[f"arr_{i}"] for i in range(len(leaves))], d["rewards"]
        if any(a.shape != b.shape or a.dtype != b.dtype for a, b in zip(saved, leaves)):
            raise ValueError(f"{f} was saved by a different training")
        carry = jax.tree.unflatten(tree, [jnp.asarray(q) for q in saved])
        self.carry = {**carry, "key": jax.random.wrap_key_data(carry["key"])}
        return rewards

    def learner(self, i: int):
        """Repeat `i`'s networks as a torch learner, for `adapters.krylov2019.play`."""
        return to_learner(jax.tree.map(lambda q: np.asarray(q[i]), self.carry["params"]), self.cfg)


def to_learner(params: dict, cfg: PpoConfig):
    import torch

    from controllers.parkinsons.krylov2019.ppo import Learner

    out = Learner(cfg, 0)
    with torch.no_grad():
        out.net.log_std.copy_(torch.tensor(float(params["log_std"])))
        for name in ("actor", "critic"):
            linear = [q for q in getattr(out.net, name) if hasattr(q, "weight")]
            for q, (w, b) in zip(linear, params[name]):
                q.weight.copy_(torch.tensor(np.asarray(w).T))
                q.bias.copy_(torch.tensor(np.asarray(b)))
    return out


# ---------------------------------------------------------------- speed


def speed(name: str, repeats: int, rollouts: int, dtype) -> dict:
    """Time per pulse; no reward, trajectory or score is looked at."""
    setting = speed_setting(name)
    cfg = setting.ppo()
    t0 = time.perf_counter()
    tr = Trainer(setting, cfg, list(range(repeats)), dtype)
    tr.run(rollouts)
    t1 = time.perf_counter()
    tr.run(rollouts)
    t2 = time.perf_counter()
    spin = jax.jit(tr.spin_up)
    jax.block_until_ready(spin(tr.carry["ens"]))
    t3 = time.perf_counter()
    jax.block_until_ready(spin(tr.carry["ens"]))
    t4 = time.perf_counter()
    per_pulse = (t2 - t1) / (rollouts * cfg.n_steps)
    resets = cfg.total_steps / cfg.episode_steps
    return {"setting": name, "device": str(jax.devices()[0]), "dtype": dtype.dtype.name, "repeats": repeats,
            "pulses_timed": rollouts * cfg.n_steps, "us_per_pulse": 1e6 * per_pulse, "spin_up_s": t4 - t3,
            "first_call_s": t1 - t0, "hours_all_repeats": (per_pulse * cfg.total_steps + resets * (t4 - t3)) / 3600}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["speed"])
    ap.add_argument("--setting", choices=list(SETTINGS), nargs="+", default=["bvdp-rect-0.03"])
    ap.add_argument("--repeats", type=int, nargs="+", default=[16])
    ap.add_argument("--rollouts", type=int, default=10)     # below one episode, so no restart is timed twice
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    a = ap.parse_args()
    if a.dtype == "float64":
        jax.config.update("jax_enable_x64", True)
    for s in a.setting:
        for e in a.repeats:
            print(json.dumps(speed(s, e, a.rollouts, getattr(jnp, a.dtype))), flush=True)


if __name__ == "__main__":
    main()
