"""The five Monte Carlo experiments (step 0). Each answers one question BEFORE we touch real market data.

  recovery      : if the world really is a Markov-switching process, does the fitted model recover it, and with how much data?
  false_regime  : if the world has NO regimes, how often does the method invent them? (BIC picks K>=2)
  calibration   : when the model says '70% chance tomorrow is the wild regime', is it right ~70% of the time? (out of sample)
  detection     : how many days after a true switch into the wild regime does the filtered probability cross 50%?
  magnitude     : can the model forecast the SIZE of tomorrow's move? (mean return vs volatility, out of sample)

All fitting is on the first part of each series and all scoring on the rest, with FROZEN parameters and FORWARD-ONLY filtering.
"""
import numpy as np
import pandas as pd

from synthetic.generators import SCENARIOS, simulate_garch, simulate_iid, simulate_markov_switching, simulate_student_t
from synthetic.hmm import (filter_probs, fit_hmm_batch, forecast_next_return, mixture_logpdf, next_state_probs)


def _simulate_many(scenario, n, n_sims, seed):
    sims = [simulate_markov_switching(scenario["P"], scenario["mu"], scenario["sigma"], n, seed=seed + s) for s in range(n_sims)]
    return (np.stack([d["ret"].to_numpy() for d in sims]), np.stack([d["state"].to_numpy() for d in sims]))


def _slice_params(params, rows=None):
    return {k: params[k] for k in ("A", "mu", "sigma")}


def recovery_experiment(scenario, n_obs_list=(500, 1000, 2000, 4000), n_sims=10, seed=0, n_restarts=3):
    """Fit the TRUE number of states on n_obs days. Report average errors against the truth (states matched by volatility rank).
    Columns: n_obs, sigma_rel_err, mu_err_bp (daily basis points), stay_prob_err, state_accuracy (filtered, forward-only)."""
    K = len(scenario["mu"])
    true_mu, true_sg, true_stay = np.array(scenario["mu"]), np.array(scenario["sigma"]), np.diag(np.array(scenario["P"]))
    rows = []
    for n in n_obs_list:
        X, S = _simulate_many(scenario, n, n_sims, seed)
        fit = fit_hmm_batch(X, K, n_restarts=n_restarts, seed=seed)
        filt = filter_probs(X, fit)
        rows.append({"n_obs": n,
                     "sigma_rel_err": float(np.mean(np.abs(fit["sigma"] - true_sg) / true_sg)),
                     "mu_err_bp": float(np.mean(np.abs(fit["mu"] - true_mu)) * 1e4),
                     "stay_prob_err": float(np.mean(np.abs(np.diagonal(fit["A"], axis1=1, axis2=2) - true_stay))),
                     "state_accuracy": float(np.mean(filt.argmax(2) == S))})
    return pd.DataFrame(rows)


def false_regime_experiment(n_obs=2000, n_sims=10, seed=0, max_k=3, n_restarts=3, positive_control="easy"):
    """For each world, fit K = 1..max_k and let BIC choose. Columns: world, share_bic_picks_regimes (K>=2), mean_chosen_k,
    median_sigma_ratio_k2 (std of the wild state / calm state in the K=2 fit). A positive control (a world that DOES have regimes)
    shows what detection looks like when it is real. For the null worlds, ANY value above ~5-10% is a false-regime rate."""
    worlds = {
        "null: iid normal": lambda s: simulate_iid(n_obs, seed=seed + s)["ret"].to_numpy(),
        "null: iid student-t(4)": lambda s: simulate_student_t(n_obs, seed=seed + s)["ret"].to_numpy(),
        "null: GARCH(1,1) vol clustering": lambda s: simulate_garch(n_obs, seed=seed + s)["ret"].to_numpy(),
    }
    sc = SCENARIOS[positive_control]
    worlds[f"REAL regimes ('{positive_control}')"] = lambda s: simulate_markov_switching(sc["P"], sc["mu"], sc["sigma"], n_obs, seed=seed + s)["ret"].to_numpy()
    rows = []
    for name, gen in worlds.items():
        X = np.stack([gen(s) for s in range(n_sims)])
        fits = {k: fit_hmm_batch(X, k, n_restarts=n_restarts, seed=seed) for k in range(1, max_k + 1)}
        bic = np.stack([fits[k]["bic"] for k in range(1, max_k + 1)], axis=1)
        chosen = bic.argmin(1) + 1
        ratio = fits[2]["sigma"][:, 1] / fits[2]["sigma"][:, 0]
        rows.append({"world": name, "share_bic_picks_regimes": float(np.mean(chosen >= 2)),
                     "mean_chosen_k": float(chosen.mean()), "median_sigma_ratio_k2": float(np.median(ratio))})
    return pd.DataFrame(rows)


def _train_test(scenario, n_train, n_test, n_sims, seed, n_restarts):
    K = len(scenario["mu"])
    X, S = _simulate_many(scenario, n_train + n_test, n_sims, seed)
    fit = fit_hmm_batch(X[:, :n_train], K, n_restarts=n_restarts, seed=seed)       # parameters from the TRAIN part only
    filt = filter_probs(X, fit)                                                    # forward-only over train + test
    return X, S, fit, filt


def calibration_experiment(scenario, n_train=2000, n_test=2000, n_sims=10, seed=0, n_restarts=3, n_bins=10):
    """Out of sample: predicted P(tomorrow is in the WILDEST state) versus how often it really is. A calibrated model has
    observed_freq close to mean_pred in every bin. Returns (table, summary) where summary holds the Brier score of the model
    and of a model that always says 'the long-run base rate'."""
    X, S, fit, filt = _train_test(scenario, n_train, n_test, n_sims, seed, n_restarts)
    K = len(scenario["mu"])
    nxt = next_state_probs(filt, fit)[:, n_train - 1:-1, K - 1]       # prediction made at close of day t for day t+1
    hit = (S[:, n_train:] == K - 1).astype(float)
    p, y = nxt.ravel(), hit.ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows = [{"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "n": int((which == i).sum()),
             "mean_pred": float(p[which == i].mean()), "observed_freq": float(y[which == i].mean())}
            for i in range(n_bins) if (which == i).any()]
    base = y.mean()
    summary = {"brier_model": float(np.mean((p - y) ** 2)), "brier_base_rate": float(np.mean((base - y) ** 2)), "base_rate": float(base)}
    return pd.DataFrame(rows), summary


def detection_experiment(scenario, n_train=2000, n_test=2000, n_sims=10, seed=0, n_restarts=3, threshold=0.5):
    """How fast and how reliably is a switch into the wildest regime noticed (forward-only)?
    lag = days from the TRUE switch until filtered P(wild) >= threshold, counted only if that happens before the spell ends.
    Returns one row: n_switches, median_lag_days, mean_lag_days, miss_rate (never crossed during the spell), false_alarm_rate
    (share of days in OTHER states when P(wild) >= threshold)."""
    X, S, fit, filt = _train_test(scenario, n_train, n_test, n_sims, seed, n_restarts)
    K = len(scenario["mu"])
    wild = K - 1
    lags, misses, fa_days, other_days = [], 0, 0, 0
    for s in range(n_sims):
        st, pw = S[s, n_train:], filt[s, n_train:, wild]
        other = st != wild
        fa_days += int(((pw >= threshold) & other).sum())
        other_days += int(other.sum())
        t = 1
        while t < len(st):
            if st[t] == wild and st[t - 1] != wild:
                end = t
                while end + 1 < len(st) and st[end + 1] == wild:
                    end += 1
                crossed = np.nonzero(pw[t:end + 1] >= threshold)[0]
                if len(crossed):
                    lags.append(int(crossed[0]))
                else:
                    misses += 1
                t = end + 1
            else:
                t += 1
    n_sw = len(lags) + misses
    return pd.DataFrame([{"n_switches": n_sw, "median_lag_days": float(np.median(lags)) if lags else np.nan,
                          "mean_lag_days": float(np.mean(lags)) if lags else np.nan,
                          "miss_rate": misses / n_sw if n_sw else np.nan,
                          "false_alarm_rate": fa_days / max(other_days, 1)}])


def magnitude_experiment(scenario, n_train=2000, n_test=2000, n_sims=10, seed=0, n_restarts=3):
    """Can the model forecast the SIZE of tomorrow's move? Out of sample, one row:
      corr_mean_forecast  : correlation of the forecast expected return with the realised next return (direction skill)
      corr_vol_forecast   : correlation of the forecast std with the realised |next return| (size skill)
      r2_mean_vs_zero     : 1 - SSE(forecast mean) / SSE(always predict 0)   (>0 means the mean forecast beats 'no change')
      logscore_gain       : average log-likelihood of the mixture forecast minus that of one fixed normal fitted on train."""
    X, S, fit, filt = _train_test(scenario, n_train, n_test, n_sims, seed, n_restarts)
    nxt = next_state_probs(filt, fit)[:, n_train - 1:-1, :]
    mean_f, std_f = forecast_next_return(nxt, fit)
    real = X[:, n_train:]
    one = fit_hmm_batch(X[:, :n_train], 1)
    uncond = (-0.5 * ((real - one["mu"]) / one["sigma"]) ** 2 - np.log(one["sigma"] * np.sqrt(2 * np.pi)))
    gain = float(np.mean(mixture_logpdf(real, nxt, fit)) - np.mean(uncond))
    cm = float(np.corrcoef(mean_f.ravel(), real.ravel())[0, 1])
    cv = float(np.corrcoef(std_f.ravel(), np.abs(real).ravel())[0, 1])
    r2 = float(1 - np.sum((real - mean_f) ** 2) / np.sum(real ** 2))
    return pd.DataFrame([{"corr_mean_forecast": cm, "corr_vol_forecast": cv, "r2_mean_vs_zero": r2, "logscore_gain": gain}])
