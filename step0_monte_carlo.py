"""STEP 0 - Monte Carlo lab: test the Markov-regime method on SYNTHETIC data where we know the truth, BEFORE any market data.

Run:   python step0_monte_carlo.py                       scenario 'easy', 20 simulated worlds per test (about 1-2 minutes)
       python step0_monte_carlo.py --scenario hard       small contrast between regimes (realistic, difficult)
       python step0_monte_carlo.py --scenario three      Bull / Sideways / Bear (3 states)
       python step0_monte_carlo.py --sims 40             more worlds = steadier numbers, slower

Nothing here touches the internet or real prices. Results are also saved to output/ as csv files.
Read docs/PROCESS.md ('Step 0') for how to interpret each table.
"""
import argparse
import time

import pandas as pd

from synthetic.experiments import (calibration_experiment, detection_experiment, false_regime_experiment,
                                   magnitude_experiment, recovery_experiment)
from synthetic.generators import SCENARIOS, stationary_distribution


def show(title, df, hint):
    pd.set_option("display.width", 200)
    print(f"\n=== {title} ===")
    print(df.round(4).to_string(index=False))
    print(f"-> {hint}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="easy")
    ap.add_argument("--sims", type=int, default=20, help="simulated worlds per experiment")
    ap.add_argument("--restarts", type=int, default=3, help="random starts per fit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sc = SCENARIOS[a.scenario]
    K = len(sc["mu"])
    print(f"Scenario '{a.scenario}': {K} states, daily mean {sc['mu']}, daily std {sc['sigma']}")
    print(f"Long-run share of time per state: {[round(float(x), 3) for x in stationary_distribution(sc['P'])]}")
    print(f"Average spell lengths (days): {[round(1 / (1 - sc['P'][i][i]), 1) for i in range(K)]}")
    t0 = time.time()
    out = {}

    out["recovery"] = recovery_experiment(sc, n_sims=a.sims, seed=a.seed, n_restarts=a.restarts)
    show("1. RECOVERY: does the fit find the truth, and how much data does it need?", out["recovery"],
         "Errors should fall as n_obs grows. mu_err_bp is in basis points per day: compare it with the true gap between state means.")

    out["false_regime"] = false_regime_experiment(n_sims=a.sims, seed=a.seed, n_restarts=a.restarts, positive_control=a.scenario if K == 2 else "easy")
    show("2. FALSE REGIMES: how often are regimes 'found' in worlds that have none?", out["false_regime"],
         "For the null worlds this should be near 0. Anything higher means 'a regime was detected' is NOT evidence of a regime.")

    cal, summ = calibration_experiment(sc, n_sims=a.sims, seed=a.seed, n_restarts=a.restarts)
    out["calibration"] = cal
    show("3. CALIBRATION (out of sample): predicted P(tomorrow is the wildest regime) vs how often it happens", cal,
         f"Good = observed_freq close to mean_pred. Brier score model {summ['brier_model']:.3f} vs always-guess-the-base-rate {summ['brier_base_rate']:.3f} (lower is better).")
    print("   NOTE: the model is correct by construction here, so this is the BEST case. Real data will be worse.")

    out["detection"] = detection_experiment(sc, n_sims=a.sims, seed=a.seed, n_restarts=a.restarts)
    show("4. DETECTION LAG: days between a true switch into the wild regime and P(wild) >= 50%", out["detection"],
         "Detection lags; it is not prediction. miss_rate = spells never flagged; false_alarm_rate = calm days flagged as wild.")

    out["magnitude"] = magnitude_experiment(sc, n_sims=a.sims, seed=a.seed, n_restarts=a.restarts)
    show("5. MAGNITUDE: can we forecast the SIZE of tomorrow's move?", out["magnitude"],
         "corr_vol_forecast (size) vs corr_mean_forecast (direction). Expect size >> direction. r2_mean_vs_zero near 0 = no direction edge.")

    for name, df in out.items():
        df.to_csv(f"output/step0_{a.scenario}_{name}.csv", index=False)
    print(f"\nSaved csv files to output/ (prefix step0_{a.scenario}_). Total time {time.time() - t0:.0f}s.")


if __name__ == "__main__":
    main()
