# Process: Markov structures for finding small pricing inconsistencies

## Why this order
A Markov model forecasts a regime or an event path. It does not know what a "fair price" is. So we first build a
yardstick for "how far is this pair from its own normal" (step 1), prove a plain version makes money after costs
(step 2), and only then ask whether a Markov layer improves it (steps 4-6).

## Hypotheses
- H-MP1 (baseline, no Markov): a standardized spread residual reverts toward its mean within h days by more than round-trip cost.
- H-MP2 (regime layer): a 2-state regime-switching mean-reversion model lets us skip "breakdown" trades, raising net Sharpe and cutting the worst losses versus H-MP1.
- H-MP3 (events): spread widenings that coincide with a fundamental event do NOT revert; widenings with no event DO.
- H-MP4 (market regime): pair convergence fails more often in the high-volatility market regime, so scaling the whole book by regime cuts drawdown.
Each is judged by the lead researcher and the user at a checkpoint, never by the code alone.

## How a Markov regime model forecasts (the two parts)
1. The CHAIN says how likely each regime is tomorrow: P(S_{t+1}=j | S_t=i) = A[i][j]. Starting from today's belief p_t (a probability for each regime) the belief for tomorrow is p_t @ A, and for h days ahead p_t @ A^h.
2. The EMISSION says what returns look like inside each regime: return ~ Normal(mu_k, sigma_k^2) (later: fat-tailed). This is where the AMOUNT of the move comes from.
Together the forecast is a DISTRIBUTION, a weighted mix of the per-regime normals: expected return = sum_k p_k mu_k, and the spread of that mix is the expected size of the move. A price forecast is exp(cumulative log return) applied to that distribution, so we always forecast returns, never price levels.
The regimes are hidden: the model infers them. The label 'Bull/Bear/Sideways' is OUR name for what the data separates, and the data mostly separates by volatility, much less by mean return.

## Step 0 (built): Monte Carlo lab, before any market data
Code: `synthetic/generators.py` (a regime-switching simulator with known truth, plus three no-regime worlds: iid normal, iid fat-tailed, GARCH volatility clustering), `synthetic/hmm.py` (a Gaussian HMM in plain numpy, fitted by EM, batch-capable, forward-only filtering), `synthetic/experiments.py` (five experiments), `step0_monte_carlo.py` (runner), `tests/test_synthetic.py`.
Scenarios: `easy` (vol 0.8% vs 2.2%), `hard` (1.0% vs 1.4%, the realistic one), `three` (Bull/Sideways/Bear).
Results from the first run (20 simulated worlds each, 2026-11-30):
| Question | easy | hard | three |
|---|---|---|---|
| Data needed for stable estimates (sigma error) | 2% at 2,000 days | 3% at 2,000 days; state accuracy only 80% | 8% at 2,000 days; state accuracy only 58-61% |
| Regimes 'found' in iid normal noise | 0% | 0% | 0% |
| Regimes 'found' in fat-tailed iid noise | 100% | 100% | 100% |
| Regimes 'found' in GARCH volatility clustering | 100% | 100% | 100% |
| Detection lag (median days), false-alarm rate | 1 day, 5% | 6 days, 12% | 1 day, 2% (but 23% of wild spells missed) |
| Correlation: size forecast / direction forecast | 0.41 / 0.03 | 0.12 / 0.01 | 0.30 / 0.03 |
What these mean:
- A detected regime is NOT evidence that regimes exist: fat tails or smooth volatility clustering alone make the method report 2 states. So on real data 'BIC picks 2 states' proves nothing; the evidence has to be out-of-sample usefulness against simple baselines (rolling volatility, VIX).
- Volatility (size) is forecastable; direction is not. In every scenario the correlation of forecast mean with the realised return is about zero while the volatility forecast has real skill. The model's value is risk, not direction.
- Bull and Sideways with similar volatility cannot be told apart even in a world where they exist; the 3-state 'Bull/Bear/Sideways' picture is mostly a 2-state volatility picture.
- With a low contrast between regimes (`hard`) the model is over-confident at the top end even though it is the correct model (predicts 94%, happens 88%), and detection takes about a week.
- Calibration shown here is the BEST case, since the model is correct by construction.
Open limits of step 0: one asset, Gaussian emissions, no jumps, no cross-asset dependence, no options or futures. Next lab modules: fat-tailed emissions, a regime-switching mean-reverting SPREAD (the mispricing model for H-MP2), and a multi-asset market-to-sector-to-stock hierarchy.

## Step 1 (built): the z-score yardstick
What exists (see `spreads/spread.py`):
- `fit_spread(log_a, log_b)` -> dict(beta, mu, sigma, half_life) from a formation window.
  spread = log(A) - beta*log(B); beta from a straight-line fit; mu, sigma = mean and std of that spread.
- `score_spread(log_a, log_b, params)` -> DataFrame(index date; spread, z) using FROZEN parameters.
- `yearly_z(prices, a, b)` -> DataFrame(index date; spread, z, year, beta, mu, sigma, half_life_form).
  Each calendar year is scored with parameters fitted on the 504 trading days strictly before that year's first day.
- `calibration_table(zdf)` -> one row per year: n_days, z_mean, z_std, share_abs_gt2, share_abs_gt3, beta, half_life_form.
- `calibration_summary(prices, tickers)` -> one row per pair across a universe.

What step 1 does NOT do: it does not say a big z will close (that is step 2), and it does not pick pairs.

How to read the calibration table: if the yardstick is honest, z in the scored year is roughly mean 0, std 1,
|z|>2 on ~4.6% of days, |z|>3 on ~0.3%. A year with z_mean far from 0 or z_std well above 1 means the pair's normal level
or wiggle moved after formation. Two causes: the relationship broke, or the hedge ratio fitted on 2 years was simply noisy
(synthetic tests show a perfectly stable pair can look "broken" in a single year this way, so one bad year is not proof).

Tests (`python -m pytest -q`) use synthetic pairs with known truth: recovery of the hedge ratio and half-life, z standardised
on its own formation window, NO LOOKAHEAD (truncating or scrambling the future changes no earlier z), correct year-start
handling, a late-starting ticker is skipped, a planted break is visible, average calibration centres on std 1.

Step-1 checkpoint (lead researcher + user): look at the plot and tables for a few pairs and for `--etf-all`.
Question to answer: for pairs that DO look related, is z calibrated often enough to be used as the trigger in step 2?

## Steps 2-6 (not built)
2. Baseline pairs strategy with entry/exit thresholds fixed in advance, costs in bps, walk-forward; gate = positive net edge out of sample.
3. Multiple-testing control: FDR cut on cointegration p-values (49 stocks = 1,176 pairs; 11 funds = 55), deflated Sharpe.
4. Regime-switching spread (forward/filtered probabilities only; smoothed or Viterbi paths are forbidden in any signal path).
5. Events: price-derived first; SEC 8-K via edgartools with acceptance time mapped to the next tradable session.
6. Market-regime overlay from an HMM on SPY features (return, 20d volatility, 60d trend).
