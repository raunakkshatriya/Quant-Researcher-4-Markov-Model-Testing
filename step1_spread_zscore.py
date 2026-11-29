"""STEP 1 - the 'inconsistency yardstick': how far is a pair from its own normal?

Run:   python step1_spread_zscore.py XLK XLF          one pair (any two tickers)
       python step1_spread_zscore.py --etf-all        all 55 pairs of the 11 sector funds (summary table only)

Only the TRAIN period is scored (up to config.TRAIN_END). The test period stays locked.
Read docs/PROCESS.md for what this step does and why. Nothing here trades: it only measures.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from data import get_prices, validate_prices
from spreads.spread import calibration_summary, calibration_table, yearly_z

ETFS = ["XLK", "XLF", "XLV", "XLE", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]


def train_only(prices):
    return prices[prices.index <= config.TRAIN_END]


def one_pair(a, b):
    prices = get_prices([a, b])
    if a not in prices.columns or b not in prices.columns:
        raise SystemExit(f"Could not get prices for both {a} and {b}.")
    validate_prices(prices)
    prices = train_only(prices)
    z = yearly_z(prices, a, b)
    if z.empty:
        raise SystemExit("No year could be scored (need 504 days of history for BOTH tickers before a year starts).")
    cal = calibration_table(z)
    pd.set_option("display.width", 200)
    print(f"\n{a} vs {b}: z-score calibration per year (ideal: z_mean~0, z_std~1, share>2 ~0.046, share>3 ~0.003)")
    print(cal.round(3).to_string())
    print(f"\nAll scored days: {len(z)}   share |z|>2: {(z['z'].abs() > 2).mean():.3f}   share |z|>3: {(z['z'].abs() > 3).mean():.3f}")
    config_out = config.__file__.rsplit("config.py", 1)[0] + "output/"
    z.to_csv(f"{config_out}step1_{a}_{b}_z.csv")
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    ax[0].plot(z.index, z["z"], lw=0.7)
    for level in (-3, -2, 2, 3):
        ax[0].axhline(level, color="red" if abs(level) == 3 else "orange", lw=0.6, ls="--")
    ax[0].set_title(f"{a} vs {b}: z-score of log({a}) - beta*log({b}); parameters re-fitted each January on the 504 days before")
    ax[1].hist(z["z"], bins=60, density=True, alpha=0.7)
    ax[1].set_title("distribution of z (a calibrated yardstick looks like a bell centred on 0 with std 1)")
    fig.tight_layout()
    fig.savefig(f"{config_out}step1_{a}_{b}_z.png", dpi=110)
    print(f"\nSaved output/step1_{a}_{b}_z.csv and output/step1_{a}_{b}_z.png")


def all_etf_pairs():
    prices = get_prices(ETFS)
    validate_prices(prices)
    summary = calibration_summary(train_only(prices), ETFS)
    pd.set_option("display.width", 200)
    print("\nAll sector-fund pairs, ordered from best to worst calibrated (median z_std closest to 1):")
    summary["dist_from_1"] = (summary["median_z_std"] - 1).abs()
    print(summary.sort_values("dist_from_1").drop(columns="dist_from_1").round(3).to_string(index=False))
    print(f"\n{len(summary)} pairs. Median of the pairs' median z_std: {summary['median_z_std'].median():.2f}")
    print("A pair whose z is NOT calibrated has a gap that wanders: a big z there is not a reliable 'inconsistency'. Step 2 filters these out.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tickers", nargs="*", help="two tickers, e.g. XLK XLF")
    ap.add_argument("--etf-all", action="store_true", help="summary for all 55 sector-fund pairs")
    args = ap.parse_args()
    if args.etf_all:
        all_etf_pairs()
    elif len(args.tickers) == 2:
        one_pair(*args.tickers)
    else:
        ap.error("give two tickers (e.g. XLK XLF) or use --etf-all")
