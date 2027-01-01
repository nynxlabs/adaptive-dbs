"""Wiring tests for the PPO pulse controller of Krylov et al. 2019 on made-up settings. No result."""
import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from adapters.interface import Controller, StimCommand  # noqa: E402
from adapters.krylov2019 import SETTINGS, Protocol, controller, measures, play, train  # noqa: E402
from adapters.pairing import check_pair  # noqa: E402
from controllers.parkinsons.krylov2019 import BVDP_REWARD, HR_REWARD, PpoConfig, Reward  # noqa: E402
from controllers.parkinsons.krylov2019 import ppo  # noqa: E402
from plants.parkinsons.krylov2019 import SIGNAL_X  # noqa: E402

# Made up: 20 units, a 16-sample window, 50-pulse episodes, a tenth of the paper's times.
TOY = {name: dataclasses.replace(s, ensemble=dataclasses.replace(s.ensemble, n=20),
                                 protocol=Protocol(on=50, steady=60, off=100, end=120, before=25))
       for name, s in SETTINGS.items()}


def toy_cfg(name="bvdp-rect-0.03", **kw):
    return TOY[name].ppo(**{"m": 16, "total_steps": 256, "episode_steps": 50, "n_steps": 32, **kw})


def test_the_paper_settings_are_the_defaults():
    c = PpoConfig(reward=BVDP_REWARD)
    assert (c.gamma, c.n_steps, c.ent_coef, c.learning_rate, c.vf_coef, c.max_grad_norm, c.lam, c.nminibatches,
            c.noptepochs, c.cliprange) == (0.99, 128, 0.01, 0.00025, 0.5, 0.5, 0.95, 4, 4, 0.2)
    assert (c.m, c.hidden, c.total_steps, c.amplitude_max) == (160, (64, 64), 10_000_000, 1.0)


def test_rewards():
    s = np.array([0.0, 1.0, 2.0, 5.0])      # mean 2, newest 5
    assert BVDP_REWARD(s, -0.5) == pytest.approx(-9 - 2 * 0.5)
    assert HR_REWARD(s, -0.5) == pytest.approx(-18 - 0.01 * 0.5)


def test_gae_against_the_definition():
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=(2, 9))
    done = np.zeros(9)
    done[4] = 1
    g, lam, last = 0.9, 0.8, 0.7
    nxt = np.append(v[1:], last)
    delta = r + g * nxt * (1 - done) - v
    want = [sum((g * lam) ** (k - t) * delta[k] for k in range(t, 9) if not done[t:k].any()) for t in range(9)]
    np.testing.assert_allclose(ppo.gae(r, v, done, last, g, lam), want, rtol=1e-5)


def batch(cfg, seed=0):
    rng = np.random.default_rng(seed)
    n = cfg.n_steps
    return [q.astype(np.float32) for q in (
        rng.normal(size=(n, cfg.m)), rng.normal(size=n), rng.normal(size=n) - 1.4, rng.normal(size=n), rng.normal(size=n))]


def test_loss_against_a_plain_version():
    cfg = toy_cfg()
    learner = ppo.Learner(cfg, 0)
    s, a, logp, v0, adv = data = batch(cfg)
    total, _ = ppo.loss(learner.net, cfg, *map(torch.as_tensor, data))
    with torch.no_grad():
        mean, v = (q.numpy() for q in learner.net(torch.as_tensor(s)))
    n_adv = (adv - adv.mean()) / adv.std()
    terms = []
    for i in range(len(a)):
        ratio = math.exp(-0.5 * (a[i] - mean[i]) ** 2 - 0.5 * math.log(2 * math.pi) - logp[i])
        ret = adv[i] + v0[i]
        near = v0[i] + min(max(v[i] - v0[i], -0.2), 0.2)
        terms.append(-min(ratio * n_adv[i], min(max(ratio, 0.8), 1.2) * n_adv[i])
                     + 0.5 * 0.5 * max((v[i] - ret) ** 2, (near - ret) ** 2))
    want = np.mean(terms) - 0.01 * 0.5 * math.log(2 * math.pi * math.e)
    assert total.item() == pytest.approx(want, rel=1e-4)


def test_ppo_learns_a_made_up_task():
    """The best height is the newest sample's sign times 0.5: the update has to find that."""
    cfg = PpoConfig(reward=Reward(0, 0), m=4, learning_rate=3e-3)
    learner, rng = ppo.Learner(cfg, 0), np.random.default_rng(0)
    for _ in range(60):
        s = rng.normal(size=(128, 4)).astype(np.float32)
        with torch.no_grad():
            mean, v = learner.net(torch.as_tensor(s))
            a = mean + learner.net.log_std.exp() * torch.as_tensor(rng.normal(size=128).astype(np.float32))
            logp = ppo.log_prob(mean, learner.net.log_std, a)
        r = -(a.numpy() - 0.5 * np.sign(s[:, -1])) ** 2
        learner.update(s, a.numpy(), logp.numpy(), v.numpy(), r - v.numpy())
    s = torch.as_tensor(rng.normal(size=(500, 4)).astype(np.float32))
    with torch.no_grad():
        err = learner.net(s)[0].numpy() - 0.5 * np.sign(s[:, -1].numpy())
    assert np.mean(err**2) < 0.08          # 0.25 for a policy that ignores the state


@pytest.mark.parametrize("name", list(SETTINGS))
def test_every_setting_pairs_with_its_plant(name):
    setting = SETTINGS[name]
    small = dataclasses.replace(setting, ensemble=dataclasses.replace(setting.ensemble, n=2))
    ctl = controller(small, small.ppo(), train=False)
    assert isinstance(ctl, Controller)
    assert check_pair(ctl.needs, small.plant(0).capabilities) == []
    assert setting.episode_steps == {"bvdp-rect": 3000, "bvdp-balanced": 7500, "hr-rect": 3000,
                                     "hr-balanced": 1875}[name.removesuffix("-0.03").removesuffix("-0.02")]


def test_the_window_holds_the_newest_samples_and_is_full_before_the_first_pulse():
    setting, cfg = TOY["bvdp-rect-0.03"], toy_cfg()
    plant, ctl = setting.plant(0), controller(setting, cfg, train=True)
    ctl.reset(0)
    with pytest.raises(RuntimeError, match="spin-up"):
        ctl.act(plant.step(1.0, StimCommand()).observation)
    ctl.reset(0)
    obs = plant.reset()
    x = obs.values[SIGNAL_X]
    for _ in range(3):
        cmd = ctl.act(obs)
        np.testing.assert_array_equal(ctl.window, x[-16:])
        k = ctl._k
        obs = plant.step(1.0, cmd).observation
        x = np.concatenate([x, obs.values[SIGNAL_X]])
    assert ctl._r[k - 1] == pytest.approx(float(cfg.reward(ctl._s[k - 1], np.clip(ctl._a[k - 1], -1, 1))), rel=1e-5)


@pytest.mark.parametrize("name", ["bvdp-balanced-0.03", "hr-rect"])
def test_train_and_play(name):
    setting, cfg = TOY[name], toy_cfg(name)
    seen = []
    a = train(setting, cfg, 7, lambda n, c: seen.append(n))
    b = train(setting, cfg, 7)
    assert a.steps == 256 and a.learner.updates == 8 and seen == [50, 100, 150, 200, 250, 256]
    for p, q in zip(a.learner.net.parameters(), b.learner.net.parameters()):
        assert torch.equal(p, q)
    before = ppo.Learner(cfg, 7).net.actor[0].weight
    assert not torch.equal(before, a.learner.net.actor[0].weight)
    run = play(setting, cfg, a.learner, 7)
    dt = setting.ensemble.dt
    assert len(run["a"]) == setting.episode_steps and len(run["x"]) == round(120 / dt)
    assert np.abs(run["a"]).max() <= 1
    np.testing.assert_array_equal(run["x"], play(setting, cfg, a.learner, 7)["x"])
    assert all(np.isfinite(v) for v in measures(setting, run).values())


# ---------------------------------------------------------------- the JAX version


@pytest.fixture(scope="module")
def jx():
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    with jax.default_device(jax.devices("cpu")[0]):
        jax.config.update("jax_enable_x64", True)
        from adapters import krylov2019_jax

        yield krylov2019_jax
    jax.config.update("jax_enable_x64", before)


@pytest.mark.parametrize("name", ["bvdp-rect-0.03", "bvdp-balanced-0.03", "hr-balanced"])
def test_jax_follows_the_plant(jx, name):
    setting = TOY[name]
    tr = jx.Trainer(setting, toy_cfg(name), [3, 4])
    plants = [setting.plant(s) for s in (3, 4)]
    heights = np.random.default_rng(1).uniform(-1, 1, (12, 2))
    ens, window, tail = (tr.carry[k] for k in ("ens", "window", "tail"))
    for a in heights:
        ens, window, tail = tr.pulse(ens, window, tail, jx.jnp.asarray(a))
        obs = [p.step(p.capabilities.min_step_s, StimCommand(amplitude=float(v), on=True)).observation
               for p, v in zip(plants, a)]
    np.testing.assert_allclose(np.asarray(ens), [p.ensemble.state for p in plants], atol=1e-8)
    k = setting.pulse.interval
    np.testing.assert_allclose(np.asarray(window)[:, -k:], [o.values[SIGNAL_X] for o in obs], atol=1e-9)


def test_jax_update_equals_the_torch_one(jx):
    jax, jnp, cfg = jx.jax, jx.jnp, toy_cfg()
    params = jx.init_params(cfg, jax.random.key(0))
    learner = jx.to_learner(params, cfg)
    opt = jx.adam_init(params)
    for k in range(3):
        data = batch(cfg, k)
        params, opt = jx.minibatch_step(params, opt, cfg, [jnp.asarray(q) for q in data])
        total, _ = ppo.loss(learner.net, cfg, *map(torch.as_tensor, data))
        learner.opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(learner.net.parameters(), cfg.max_grad_norm)
        learner.opt.step()
    for p, q in zip(jx.to_learner(params, cfg).net.parameters(), learner.net.parameters()):
        np.testing.assert_allclose(p.detach().numpy(), q.detach().numpy(), atol=2e-6)
    rng = np.random.default_rng(0)
    r, v = rng.normal(size=(2, 20))
    done = (rng.uniform(size=20) < 0.2).astype(float)
    np.testing.assert_allclose(jx.gae(r, v, done, jnp.asarray(0.3), 0.99, 0.95),
                               ppo.gae(r, v, done, 0.3, 0.99, 0.95), rtol=1e-5)


def test_jax_trains_across_an_episode_end(jx):
    setting, cfg = TOY["bvdp-rect-0.03"], toy_cfg()
    tr = jx.Trainer(setting, cfg, [0, 1])
    start = np.asarray(tr.carry["params"]["actor"][0][0])
    r = tr.run(4)                                   # 128 pulses: two restarts
    assert r.shape == (4, 2) and np.isfinite(r).all()
    assert int(tr.carry["t"]) == 128 - 2 * 50
    assert np.abs(np.asarray(tr.carry["params"]["actor"][0][0]) - start).max() > 0
    run = play(setting, cfg, tr.learner(1), 1)      # the trained networks play on the numpy plant
    assert np.isfinite(run["x"]).all()


@pytest.mark.parametrize("name,timing", [("bvdp-balanced-0.03", "before"), ("hr-rect", "after")])
def test_a_jax_rollout_matches_the_plant_and_the_torch_learner(jx, name, timing):
    """A whole rollout and its update, replayed with the numpy plant and torch. One minibatch per
    epoch, so the shuffling (whose random numbers differ) doesn't matter."""
    setting, seed = TOY[name], 5
    cfg = toy_cfg(name, n_steps=64, nminibatches=1, reward_state=timing)     # an episode ends inside
    tr = jx.Trainer(setting, cfg, [seed, 6])
    learner = tr.learner(0)
    c = tr.carry
    env = tuple(c[k] for k in ("ens", "window", "tail", "t", "key"))
    env, out = jx.lax.scan(lambda q, u: tr._decide(c["params"], q, u), env, length=64)
    s, a, logp, v, r = (np.asarray(q)[:, 0] for q in out[:5])
    done = np.asarray(out[5])                        # shared by the repeats
    given = np.clip(a, -1, 1)
    assert done.tolist() == [float(i == 49) for i in range(64)]

    plant = setting.plant(seed)                      # the first episode, on the plant itself
    x = plant.reset().values[SIGNAL_X]
    for i in range(50):
        np.testing.assert_allclose(s[i], x[-16:], atol=1e-6)
        state = x[-16:]
        x = np.concatenate([x, plant.step(plant.capabilities.min_step_s, StimCommand(
            amplitude=float(given[i]), on=True)).observation.values[SIGNAL_X]])
        assert r[i] == pytest.approx(cfg.reward(state if timing == "before" else x[-16:], given[i]), abs=1e-5)

    with torch.no_grad():
        mean, value = learner.net(torch.as_tensor(s))
        np.testing.assert_allclose(logp, ppo.log_prob(mean, learner.net.log_std, torch.as_tensor(a)), atol=1e-5)
        np.testing.assert_allclose(v, value, atol=1e-5)
        last = learner.net(torch.as_tensor(np.asarray(env[1])[:1].astype(np.float32)))[1].item()
    learner.update(s, a, logp, v, ppo.gae(r, v, done, last, cfg.gamma, cfg.lam))
    tr.run(1)                                        # the same rollout, through the trainer
    for p, q in zip(tr.learner(0).net.parameters(), learner.net.parameters()):
        np.testing.assert_allclose(p.detach().numpy(), q.detach().numpy(), atol=1e-5)
