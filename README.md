# Quant-Researcher-4-Markov-Model-Testing
Test for different Markov Models using freely available data of the finance market.

Goal: find small, slow statistical mispricings (pairs, sector funds, stocks vs funds) and test whether Markov
structures (regime-switching spreads, event sequences) help decide WHEN a mispricing is likely to close.
Research and paper-trading methodology only. Not investment advice.

## Status
| Step | What | State |
|------|------|-------|
| 0 | Monte Carlo lab: test the regime method on synthetic data with known truth | built |
| 1 | Spread z-score yardstick + calibration check | built (run it, then we judge) |
| 2 | Pairs baseline with NO Markov layer, net of costs | next |
| 3 | False-discovery control (FDR + deflated Sharpe) | |
| 4 | Regime-switching spread (the Markov layer) | |
| 5 | Event classifier (price events, SEC 8-K) | |
| 6 | Market-regime overlay (SPY HMM) | |

Plan and hypotheses: `docs/PROCESS.md`. Free data sources, their limits and the call budget: `docs/DATA_SOURCES.md`.

## Setup on Windows (PowerShell), Python 3.13
```powershell
git clone https://github.com/raunakkshatriya/Quant-Researcher-4-Markov-Model-Testing.git
cd Quant-Researcher-4-Markov-Model-Testing
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```
If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.
Next time, just `git pull` and activate the venv.

## Run step 0 (Monte Carlo lab, no internet needed)
```powershell
python step0_monte_carlo.py                    # 'easy' scenario, about 1 minute
python step0_monte_carlo.py --scenario hard
python step0_monte_carlo.py --scenario three   # Bull / Sideways / Bear
```

## Run step 1
```powershell
python step1_spread_zscore.py XLK XLF
python step1_spread_zscore.py --etf-all
```
Outputs go to `output/` (not committed). Prices are downloaded once into `data/` (not committed); delete the csv files there to refresh.

## Rules every step follows
- Train = up to 2025-12-31. Test = 2026-01-01 onward, locked until a step's final check.
- Every parameter is estimated only from data strictly BEFORE the day it is applied.
- A signal at the close of day t is traded at the close of day t+1.
- Every variant tried is logged (from step 2) so we know how many trials we ran.

## Provenance
`config.py` and `data.py` are trimmed copies from Quant-Researcher-3 (commit 20ef68c). `spreads/spread.half_life` uses
the same formula as that repo's `strategies/pairs/strategy.py`. The copies may drift apart on purpose.
