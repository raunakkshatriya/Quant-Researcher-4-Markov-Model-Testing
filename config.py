"""Settings shared by every step. Change them here, once.
(Copied from Quant-Researcher-3, commit 20ef68c, keeping only what this repo uses.)"""
import pandas as pd

START_CAPITAL = 100.0                    # every strategy starts with $100
TRAIN_END = pd.Timestamp("2025-12-31")   # up to here = TRAIN (we may look at it to choose settings)
TEST_START = pd.Timestamp("2026-01-01")  # from here  = TEST  (honest check, never used to choose settings)

# Signal is computed with the close of day t; we trade at the close of day t + EXEC_DELAY_DAYS.
EXEC_DELAY_DAYS = 1
