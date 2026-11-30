# Data sources, free-tier limits and the call budget

Limits last checked 2026-11-30 from public documentation and user reports. They change without notice: re-verify a number before depending on it. Items marked (verify) rest on a single secondary source.

## The key idea: history is cheap, freshness and depth are expensive
One request returns a ticker's WHOLE daily history. Backfilling about 75 tickers costs about 75 requests per source, once. Limits only bite for: daily top-ups, intraday bars, options chains, per-filing SEC work, and sources that cap history. So the plan is: backfill once, cache to disk, then append small daily increments. Never re-download.

Universe: 49 stocks + 11 sector ETFs + about 15 market/macro proxies (SPY, QQQ, IWM, DIA, TLT, HYG, LQD, GLD, USO, UUP, EEM, ^VIX, ^GSPC, ...) = about 75 tickers.

## Sources
| Source | Free limit | History / content | Role in this project | Our self-imposed budget |
|---|---|---|---|---|
| yfinance (Yahoo) | No published limit. Unofficial; returns 429 "Too Many Requests"; blocks can last more than 24 h. One reported cutoff: about 950 of 7,000 tickers in a day | Daily history back to the 1990s for most tickers; current option chains only; intraday only for recent windows (verify) | PRIMARY daily prices | At most 100 tickers per session, 1-3 s jittered sleep, exponential backoff, STOP after 3 failures in a row and resume next day |
| Alpaca (you have keys) | 200 requests/min; IEX-only feed; cannot query the latest 15 minutes | Bars since 2016; options: indicative feed only; news has no history (you found this) | INDEPENDENT second source to validate yfinance; later intraday; paper trading | At most 120 requests/min, multi-symbol requests. Do NOT use its volume (IEX only is a fraction of the market) |
| SEC EDGAR via edgartools | Hard cap 10 requests/second per IP; must declare name + email in the User-Agent or get 403; violations give a block of 10 min to 24 h | Filings from 1994/95; quarterly and daily index files; submissions JSON per company | Events (8-K item codes with acceptance time) | At most 5 requests/second. Use the quarterly index files to find every 8-K in 1 request per quarter, not 1 request per company |
| FRED | Free key; 120 requests/min. Some reports mention lower limits on observations and a daily cap (verify) | Rates, yield curve, credit spreads, VIX close | Macro and volatility features | At most 30 requests/min; about 30 series, 1 request each |
| Cboe | Free CSV downloads, links change often | VIX from 1990, other volatility indices (VIX9D, OVX, GVZ, ...) | Cross-check of VIX | A few files, by hand or with a fallback to FRED / ^VIX |
| Tiingo | 50 requests/hour, 1,000/day, 500 unique symbols/month (verify) | End-of-day, long history | THIRD source on a validation sample of about 30 tickers | 1 hour of calls, once; never bulk |
| Twelve Data | 8 requests/min, 800/day | US equities, forex, crypto; 5,000 data points per request | FX rates later; backup | Only when the FX phase starts |
| Alpha Vantage | 25 requests/day, 5/min; free daily history capped at the latest 100 points | Tiny | Not used (spot checks at most) | 0 |
| Polygon | 5 requests/min on the free tier | Limited | Emergency backup only | 0 |
| EODHD (20 calls/day), Marketstack (1,000/month, 12 months) | Too small | | Not used | 0 |

## What free data CANNOT give (the real gaps, and what we do instead)
1. **Historical option chains / implied-volatility surfaces.** None free. Plan: start a daily end-of-day snapshot collector now (current chains via yfinance or Alpaca's indicative feed, saved one file per day) so we own a history after 12 months. Meanwhile use the VIX family as implied-volatility proxies. Rough cost: SPY plus 10 names, nearest 8 expiries each = about 100 requests/day (estimate).
2. **Futures.** yfinance continuous contracts (ES=F etc.) are short and not roll-adjusted. Use index/ETF proxies first.
3. **Survivorship bias.** Our 49 stocks are today's survivors; delisted companies are missing, so stock-level results are optimistic. Index and ETF results are less affected. Report this next to every stock-level result.
4. **Tick/quote data.** Not free. Order-book Markov models are out of scope.
5. **Point-in-time fundamentals and earnings dates.** yfinance is weak here; EDGAR filing timestamps (8-K item 2.02) are the reliable free substitute.

## Allocation schedule
**Phase A, backfill (once, one evening, about 400 requests in total)**
- yfinance: 75 tickers x 1 request, 2 s apart = about 3 minutes. If blocked, stop and resume tomorrow (the cache makes it resumable).
- FRED: about 30 requests. Cboe VIX file: 1-2.
- Alpaca validation: about 20-75 requests (multi-symbol, 10,000-bar pages), well under 200/min.
- Tiingo validation: 30 symbols, spread over an hour.
- EDGAR: about 100 index requests (25 years x 4 quarters) then about 60 submissions requests for our tickers.

**Phase B, daily top-up (automated after the close; EDGAR indexes are published nightly from about 22:00 ET)**
- yfinance 75 tickers x last few days, once a day, never in a loop. Alpaca the same. FRED about 30. EDGAR daily index 1-2.

**Phase C, option snapshots** (about 100 requests/day, 2 s apart, about 4 minutes). **Phase D, intraday** only if a hypothesis needs it (Alpaca 200/min).

## Safety rules in code (to be built)
- Cache first; every download writes to disk before returning.
- A per-source usage ledger (JSON, resets daily) refuses any call over budget.
- Circuit breaker: 3 consecutive 429/403 responses stop that source for the session.
- Fallback order for prices: yfinance, then Alpaca, then Tiingo. Macro: FRED, then Cboe. Any fallback value is flagged in the data.
- Validation: any series behind a reported result must match a second source (close differs by more than 0.5% on at most 0.5% of days).
- Keys live in a local `.env` (gitignored), never in chat or in commits.

## What you need to set up (free)
- FRED API key (fred.stlouisfed.org, My Account, API Keys): needed.
- EDGAR identity: your name and email in the `EDGAR_IDENTITY` setting: required by the SEC.
- Alpaca keys: you already have them.
- Tiingo token: optional, for validation only. Twelve Data key: optional, for the FX phase.
