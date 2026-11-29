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
