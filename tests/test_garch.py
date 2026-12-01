"""GJR-GARCH: fitting data simulated from known parameters recovers them; in the simulated GJR-GARCH
world the planners' variance tracker knows the true variance exactly."""

import numpy as np
import pytest

from backtest import load_episodes, make_env
from strategies.models import fit_gjr_garch, make_model, simulate_fitted_gjr_garch

# per-day parameters in decimal units (mu 0.03% a day, ...)
TRUE = dict(mu=3e-4, omega=3e-6, alpha=0.02, gamma=0.15, beta=0.88, vol_intercept=0.05, vol_slope=0.9, steps_per_year=252)


def test_fit_recovers_known_parameters():
    rng = np.random.default_rng(0)
    model = {**TRUE, "resid": rng.standard_normal(200_000), "start_var": np.array([1e-4])}
    spots, vols = simulate_fitted_gjr_garch(model, n_paths=1, n_steps=6000, seed=1)
    fitted = fit_gjr_garch(spots[0], vols[0])
    assert fitted["beta"] == pytest.approx(TRUE["beta"], abs=0.04)
    assert fitted["gamma"] == pytest.approx(TRUE["gamma"], abs=0.06)
    assert fitted["persistence"] == pytest.approx(TRUE["alpha"] + TRUE["gamma"] / 2 + TRUE["beta"], abs=0.02)
    assert fitted["vol_slope"] == pytest.approx(TRUE["vol_slope"], abs=0.1)
    assert np.std(fitted["resid"]) == pytest.approx(1.0, abs=0.05)


def test_simulated_paths_start_at_100_and_have_positive_vol():
    model = {**TRUE, "resid": np.random.default_rng(0).standard_normal(1000), "start_var": np.array([5e-5, 2e-4])}
    spots, vols = simulate_fitted_gjr_garch(model, n_paths=50, n_steps=21, seed=0)
    assert spots.shape == (50, 22) and np.all(spots[:, 0] == 100.0) and vols.min() > 0


def test_planner_tracks_the_true_variance_of_a_simulated_path():
    """gjr_garch_bench's setup: one long simulated path, option priced at the true vol. DP and MPC start each
    episode from that vol and update it with each return, so they must hold the simulator's variance exactly."""
    garch = dict(mu=0.0, omega=2.5747e-06, alpha=1.2745e-08, gamma=0.22016, beta=0.86306)
    cfg = {"data": {"source": "gjr_garch", "n_steps": 4200, **garch, "seed": 3}, "vol": {"type": "true"},
           "option": {"type": "call", "moneyness": 1.0, "maturity_steps": 21},
           "market": {"rate": 0.0, "cost_bps": 10, "steps_per_year": 252}, "split": {"test_start": 2100}}
    episodes, _ = load_episodes(cfg)
    env, model = make_env(cfg), make_model({"type": "gjr_garch", **garch})
    assert len(episodes) == 100 and np.ptp([ep.vols[0] for ep in episodes]) > 0.02   # options start in different regimes
    for ep in episodes:
        model.reset()
        obs, done = env.reset(ep), False
        while not done:
            model.observe(obs)
            assert model.v == pytest.approx(obs.vol**2 * obs.tau / obs.steps_left, rel=1e-10)
            obs, _, done, _ = env.step(obs.delta)
