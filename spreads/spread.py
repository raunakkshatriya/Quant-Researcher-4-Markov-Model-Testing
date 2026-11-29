"""STEP 1: turn two prices into ONE number that says how far the pair is from its own normal.

The number is the z-score of the pair's "spread":
    spread = log(price A) - beta * log(price B)          (beta = hedge ratio)
    z      = (spread - mu) / sigma                       (mu, sigma = the spread's usual level and wiggle)

z = 0 means "exactly normal", z = +2 means "A is unusually expensive versus B", z = -2 the opposite.
We call a big |z| an "inconsistency" candidate. Whether it actually closes again is tested in step 2.

THE ONE RULE THAT MATTERS: beta, mu and sigma are estimated ONLY from the FORM_DAYS trading days
BEFORE the day being scored, and are then frozen for that whole calendar year. Estimating them on
data that includes the day being scored would be looking into the future.
"""
from itertools import combinations

import numpy as np
import pandas as pd

FORM_DAYS = 504   # trailing trading days (about 2 years) used to estimate beta, mu, sigma

EMPTY_COLUMNS = ["spread", "z", "year", "beta", "mu", "sigma", "half_life_form"]


def half_life(spread):
    """Days for the gap to close halfway (same formula as Quant-Researcher-3's pairs strategy).
    Returns infinity if the gap does not mean-revert at all."""
    s = np.asarray(spread, dtype=float)
    lag, change = s[:-1], np.diff(s)
    x = lag - lag.mean()
    denom = (x * x).sum()
    if denom == 0:
        return np.inf
    phi = (x * (change - change.mean())).sum() / denom
    b = 1.0 + phi
    if not 0.0 < b < 1.0:
        return np.inf
    return float(-np.log(2) / np.log(b))


def fit_spread(log_a, log_b):
    """Estimate the spread's parameters from a FORMATION window of log prices.
    Returns a dict: beta, mu, sigma, half_life. Uses nothing outside the two arrays you pass."""
    ya = np.asarray(log_a, dtype=float)
    xb = np.asarray(log_b, dtype=float)
    beta, _alpha = np.polyfit(xb, ya, 1)
    spread = ya - beta * xb
    return {"beta": float(beta), "mu": float(spread.mean()),
            "sigma": float(spread.std(ddof=1)), "half_life": half_life(spread)}


def score_spread(log_a, log_b, params):
    """Apply FROZEN parameters to log prices (pandas Series). Returns a table with columns spread, z."""
    spread = log_a - params["beta"] * log_b
    return pd.DataFrame({"spread": spread, "z": (spread - params["mu"]) / params["sigma"]})


def first_day_positions(index):
    """Row numbers of the first trading day of each calendar year in the index."""
    first = pd.Series(np.arange(len(index)), index=index).groupby(index.year).min()
    return [int(p) for p in first.to_numpy()]


def yearly_z(prices, a, b, form_days=FORM_DAYS):
    """Daily z-score of the pair (a, b), with parameters re-estimated once per calendar year.

    For each year Y whose first trading day is row `pos` (and pos >= form_days):
      formation window = rows [pos - form_days, pos)   <- strictly BEFORE the first scored day
      scored rows      = rows [pos, first row of Y+1)  <- parameters frozen for the whole year
    Years where the formation window has a missing price (a ticker that did not exist yet) are skipped.

    Returns one row per scored day. Index: date. Columns:
      spread (float), z (float), year (int), beta, mu, sigma (float), half_life_form (float: formation-window half-life)
    """
    logp = np.log(prices[[a, b]])
    starts = first_day_positions(prices.index) + [len(prices)]
    frames = []
    for pos, nxt in zip(starts[:-1], starts[1:]):
        if pos < form_days:
            continue
        window = logp.iloc[pos - form_days: pos]
        if window.isna().any().any():
            continue
        scoring = logp.iloc[pos:nxt].dropna()
        if scoring.empty:
            continue
        params = fit_spread(window[a], window[b])
        if not params["sigma"] > 0:
            continue
        out = score_spread(scoring[a], scoring[b], params)
        out["year"] = int(prices.index[pos].year)
        out["beta"], out["mu"], out["sigma"] = params["beta"], params["mu"], params["sigma"]
        out["half_life_form"] = params["half_life"]
        frames.append(out)
    return pd.concat(frames) if frames else pd.DataFrame(columns=EMPTY_COLUMNS)


def calibration_table(zdf):
    """Is z a trustworthy yardstick? One row per scored year. If the formation-window estimates were
    right, z in the following year should look like a standard normal: mean ~0, std ~1, |z|>2 on about
    4.6% of days, |z|>3 on about 0.3%. A mean far from 0 or a std far above 1 means the spread's normal
    level or wiggle MOVED after formation, so a big z is not a reliable 'inconsistency' that year.

    Columns: n_days, z_mean, z_std, share_abs_gt2, share_abs_gt3, beta, half_life_form
    (z_std etc. are measured on the scored year itself: this is a DIAGNOSTIC, never used to trade)."""
    if zdf.empty:
        return pd.DataFrame(columns=["n_days", "z_mean", "z_std", "share_abs_gt2", "share_abs_gt3", "beta", "half_life_form"])
    g = zdf.groupby("year")
    return pd.DataFrame({
        "n_days": g["z"].size(),
        "z_mean": g["z"].mean(),
        "z_std": g["z"].std(ddof=1),
        "share_abs_gt2": g["z"].apply(lambda s: float((s.abs() > 2).mean())),
        "share_abs_gt3": g["z"].apply(lambda s: float((s.abs() > 3).mean())),
        "beta": g["beta"].first(),
        "half_life_form": g["half_life_form"].first(),
    })


def calibration_summary(prices, tickers, form_days=FORM_DAYS):
    """Run yearly_z for EVERY pair of the given tickers and summarise how well-calibrated each pair's z is.
    One row per pair. Columns: a, b, years, median_z_std, share_years_z_std_gt_1_5, median_abs_z_mean.
    Pairs with no scorable year are left out."""
    rows = []
    have = [t for t in sorted(tickers) if t in prices.columns]
    for a, b in combinations(have, 2):
        cal = calibration_table(yearly_z(prices, a, b, form_days))
        if cal.empty:
            continue
        rows.append({"a": a, "b": b, "years": len(cal),
                     "median_z_std": float(cal["z_std"].median()),
                     "share_years_z_std_gt_1_5": float((cal["z_std"] > 1.5).mean()),
                     "median_abs_z_mean": float(cal["z_mean"].abs().median())})
    cols = ["a", "b", "years", "median_z_std", "share_years_z_std_gt_1_5", "median_abs_z_mean"]
    return pd.DataFrame(rows, columns=cols)
