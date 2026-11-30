"""Step 0 tests: the simulator and the HMM, checked against truth we planted."""
import numpy as np
import pandas as pd
import pytest

from synthetic import experiments as E
from synthetic.generators import SCENARIOS, simulate_markov_switching, stationary_distribution, to_price
from synthetic.hmm import filter_probs, fit_hmm, fit_hmm_batch, next_state_probs, smooth_probs

EASY = SCENARIOS["easy"]


def easy_series(n=3000, seed=1):
    return simulate_markov_switching(EASY["P"], EASY["mu"], EASY["sigma"], n, seed=seed)


def test_simulator_reproduces_its_own_transition_matrix():
    d = simulate_markov_switching(EASY["P"], EASY["mu"], EASY["sigma"], 60000, seed=2)
    s = d["state"].to_numpy()
    counts = np.zeros((2, 2))
    for a, b in zip(s[:-1], s[1:]):
        counts[a, b] += 1
    est = counts / counts.sum(1, keepdims=True)
    assert np.allclose(est, EASY["P"], atol=0.01)
    assert abs((s == 1).mean() - stationary_distribution(EASY["P"])[1]) < 0.03


def test_simulator_is_repeatable_and_validates_input():
    a, b = easy_series(500, 7), easy_series(500, 7)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError):
        simulate_markov_switching([[0.9, 0.2], [0.1, 0.9]], [0, 0], [0.01, 0.02], 10)
    assert to_price([0.0, 0.0])[-1] == 100.0


def test_em_never_goes_downhill_and_states_are_sorted_by_volatility():
    p = fit_hmm(easy_series()["ret"].to_numpy(), 2)
    path = p["loglik_path"]
    assert path.shape[0] >= 2
    assert (np.diff(path, axis=0) > -1e-3).all()
    assert p["sigma"][0] < p["sigma"][1]
    assert np.allclose(p["A"].sum(1), 1.0)


def test_fit_recovers_known_parameters():
    d = easy_series(4000)
    p = fit_hmm(d["ret"].to_numpy(), 2)
    assert np.allclose(p["sigma"], EASY["sigma"], rtol=0.12)
    assert np.allclose(np.diag(p["A"]), np.diag(EASY["P"]), atol=0.03)
    f = filter_probs(d["ret"], p)
    assert (f.to_numpy().argmax(1) == d["state"].to_numpy()).mean() > 0.85
    assert np.allclose(f.sum(axis=1), 1.0)


def test_filtered_probabilities_use_no_future_data():
    d = easy_series(1500)
    p = fit_hmm(d["ret"].to_numpy(), 2)
    full = filter_probs(d["ret"], p)
    cut = 900
    pd.testing.assert_frame_equal(full.iloc[:cut], filter_probs(d["ret"].iloc[:cut], p))
    wrecked = d["ret"].copy()
    wrecked.iloc[cut:] = wrecked.iloc[cut:] * 5.0
    pd.testing.assert_frame_equal(full.iloc[:cut], filter_probs(wrecked, p).iloc[:cut])


def test_smoothed_probabilities_DO_use_the_future_so_they_must_never_trade():
    d = easy_series(1500)
    p = fit_hmm(d["ret"].to_numpy(), 2)
    a = smooth_probs(d["ret"].to_numpy(), p)
    b = smooth_probs(d["ret"].iloc[:900].to_numpy(), p)
    assert not np.allclose(a.iloc[:900].to_numpy(), b.to_numpy())


def test_next_state_probabilities_are_proper_probabilities():
    d = easy_series(1000)
    p = fit_hmm(d["ret"].to_numpy(), 2)
    n = next_state_probs(filter_probs(d["ret"], p), p)
    assert np.allclose(n.sum(axis=1), 1.0) and (n.to_numpy() >= 0).all()


def test_one_state_fit_matches_sample_mean_and_std():
    x = np.random.default_rng(0).normal(0.001, 0.02, 3000)
    p = fit_hmm(x, 1)
    assert abs(p["mu"][0] - x.mean()) < 1e-12 and abs(p["sigma"][0] - x.std()) < 1e-12


def test_recovery_improves_with_more_data():
    r = E.recovery_experiment(EASY, n_obs_list=(300, 3000), n_sims=6)
    assert r.loc[1, "sigma_rel_err"] < r.loc[0, "sigma_rel_err"]
    assert r.loc[1, "state_accuracy"] > 0.85


def test_false_regime_lesson_regimes_are_found_in_worlds_without_them():
    r = E.false_regime_experiment(n_obs=2000, n_sims=6).set_index("world")
    assert r.loc["null: iid normal", "share_bic_picks_regimes"] <= 0.35        # pure noise: mostly stays at one state
    assert r.loc["null: iid student-t(4)", "share_bic_picks_regimes"] >= 0.5   # fat tails alone look like 'regimes'
    assert r.loc["null: GARCH(1,1) vol clustering", "share_bic_picks_regimes"] >= 0.5
    assert r.loc[[i for i in r.index if i.startswith("REAL")][0], "share_bic_picks_regimes"] >= 0.8


def test_calibration_detection_and_magnitude_behave_as_expected_in_the_easy_world():
    cal, summ = E.calibration_experiment(EASY, n_sims=6)
    assert summ["brier_model"] < summ["brier_base_rate"]
    assert (cal["mean_pred"] - cal["observed_freq"]).abs().max() < 0.15
    det = E.detection_experiment(EASY, n_sims=6).iloc[0]
    assert det["n_switches"] > 20 and det["median_lag_days"] <= 4 and det["false_alarm_rate"] < 0.2
    mag = E.magnitude_experiment(EASY, n_sims=6).iloc[0]
    assert mag["corr_vol_forecast"] > 0.25 and mag["corr_vol_forecast"] > mag["corr_mean_forecast"]
    assert mag["logscore_gain"] > 0
