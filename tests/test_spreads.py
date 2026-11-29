"""Step 1 tests. All use SYNTHETIC prices where we know the truth, so a failure means the code is wrong."""
import numpy as np
import pandas as pd

from spreads.spread import (calibration_summary, calibration_table, fit_spread, half_life,
                            score_spread, yearly_z)


def make_pair(n=2000, seed=0, phi=0.9, beta=1.2, noise=0.01, shift_from=None, shift=0.0):
    """Two price columns A, B. log B is a random walk; log A = 0.5 + beta*log B + an OU gap (AR(1) with coefficient phi).
    Optionally the gap's level jumps by `shift` from the date `shift_from` on (a 'broken relationship')."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    log_b = 4.0 + np.cumsum(rng.normal(0, 0.01, n))
    gap = np.zeros(n)
    for t in range(1, n):
        gap[t] = phi * gap[t - 1] + rng.normal(0, noise)
    log_a = 0.5 + beta * log_b + gap
    if shift_from is not None:
        log_a = log_a + np.where(idx >= pd.Timestamp(shift_from), shift, 0.0)
    return pd.DataFrame({"A": np.exp(log_a), "B": np.exp(log_b)}, index=idx)


def test_fit_recovers_known_beta_and_half_life():
    p = make_pair()
    f = fit_spread(np.log(p["A"].iloc[:1000]), np.log(p["B"].iloc[:1000]))
    assert abs(f["beta"] - 1.2) < 0.05
    true_hl = -np.log(2) / np.log(0.9)          # about 6.6 days
    assert 4.0 < f["half_life"] < 10.0, (f["half_life"], true_hl)


def test_z_is_standardised_on_its_own_formation_window():
    p = make_pair()
    la, lb = np.log(p["A"].iloc[:504]), np.log(p["B"].iloc[:504])
    z = score_spread(la, lb, fit_spread(la, lb))["z"]
    assert abs(z.mean()) < 1e-9
    assert abs(z.std(ddof=1) - 1.0) < 1e-9


def test_random_walk_spread_has_no_short_half_life():
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(0, 1, 2000))
    assert half_life(walk) > 60


def test_no_lookahead_truncating_or_changing_the_future_changes_nothing():
    p = make_pair()
    full = yearly_z(p, "A", "B")
    cut = 1500
    truncated = yearly_z(p.iloc[:cut], "A", "B")
    common = truncated.index
    pd.testing.assert_frame_equal(full.loc[common], truncated)
    scrambled = p.copy()
    scrambled.iloc[cut:] = scrambled.iloc[cut:] * 3.0           # wreck everything after the cut
    changed = yearly_z(scrambled, "A", "B")
    pd.testing.assert_frame_equal(full.loc[common], changed.loc[common])


def test_first_scored_day_is_a_year_start_with_enough_history():
    p = make_pair()
    z = yearly_z(p, "A", "B")
    assert z.index[0] >= p.index[504]
    assert z.index[0].year == z["year"].iloc[0]
    assert z.index.is_monotonic_increasing and not z.index.has_duplicates


def test_calibrated_on_a_stable_pair():
    # One year of a persistent gap is a small sample, so single years wander (z_std from ~0.7 to ~1.9 happens by chance).
    # The honest check is the AVERAGE behaviour over many synthetic pairs: it must centre on 1 for z_std and 0 for z_mean.
    stds, means = [], []
    for seed in range(10):
        cal = calibration_table(yearly_z(make_pair(seed=seed), "A", "B"))
        assert len(cal) >= 4
        stds += list(cal["z_std"])
        means += list(cal["z_mean"])
    assert 0.85 < float(np.median(stds)) < 1.2, np.median(stds)
    assert abs(float(np.mean(means))) < 0.35, np.mean(means)
    assert max(stds) < 3.0


def test_a_broken_relationship_is_visible_in_the_calibration_table():
    p = make_pair(shift_from="2016-01-01", shift=0.5)
    cal = calibration_table(yearly_z(p, "A", "B"))
    assert cal.loc[2016, "z_mean"] > 5          # the gap jumped far above its old normal
    assert cal.loc[2016, "share_abs_gt3"] > 0.9


def test_ticker_that_starts_late_is_skipped_not_crashed():
    p = make_pair()
    p.iloc[:900, p.columns.get_loc("B")] = np.nan                 # B 'did not exist' for the first 900 days
    z = yearly_z(p, "A", "B")
    assert not z.empty
    assert z.index[0] >= p.index[900 + 504 - 1]                   # needs a full formation window of real prices


def test_summary_has_one_row_per_pair():
    p = make_pair()
    p["C"] = p["B"] * 1.0
    s = calibration_summary(p, ["A", "B", "C"])
    assert len(s) == 3 and set(s["a"]) <= {"A", "B"}
