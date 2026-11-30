"""Synthetic return generators for the Monte Carlo lab (step 0). Every generator is seeded, so every result is repeatable.

Two kinds:
  * markov_switching: the world our model ASSUMES (hidden regimes follow a Markov chain). We know the true regimes.
  * nulls (iid, student_t, garch): worlds with NO Markov regimes at all. A good method must not 'find' regimes in them.
Returns are DAILY LOG returns (0.01 = 1%).
"""
import numpy as np
import pandas as pd

START_DATE = "2000-01-03"


def _frame(ret, states=None):
    idx = pd.bdate_range(START_DATE, periods=len(ret))
    out = pd.DataFrame({"ret": np.asarray(ret, dtype=float)}, index=idx)
    if states is not None:
        out["state"] = np.asarray(states, dtype=int)
    return out


def stationary_distribution(P, iters=2000):
    """Long-run share of time in each state (left eigenvector of P with eigenvalue 1), by power iteration."""
    P = np.asarray(P, dtype=float)
    pi = np.full(P.shape[0], 1.0 / P.shape[0])
    for _ in range(iters):
        pi = pi @ P
    return pi / pi.sum()


def simulate_markov_switching(P, mu, sigma, n, seed=0):
    """Hidden state S_t follows a Markov chain with transition matrix P; return_t ~ Normal(mu[S_t], sigma[S_t]^2).

    P: K x K row-stochastic matrix. mu, sigma: length-K daily mean and std per state. n: number of days.
    Returns DataFrame (business-day index): ret (float), state (int, 0..K-1)."""
    P, mu, sigma = np.asarray(P, float), np.asarray(mu, float), np.asarray(sigma, float)
    K = len(mu)
    if P.shape != (K, K) or not np.allclose(P.sum(axis=1), 1.0):
        raise ValueError("P must be a K x K matrix whose rows sum to 1")
    rng = np.random.default_rng(seed)
    cum = np.cumsum(P, axis=1)
    u = rng.random(n)
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(K, p=stationary_distribution(P))
    for t in range(1, n):
        states[t] = min(int(np.searchsorted(cum[states[t - 1]], u[t], side="right")), K - 1)
    ret = mu[states] + sigma[states] * rng.standard_normal(n)
    return _frame(ret, states)


def simulate_iid(n, mu=0.0003, sigma=0.012, seed=0):
    """NULL 1: independent Normal returns. No regimes, no clustering."""
    rng = np.random.default_rng(seed)
    return _frame(mu + sigma * rng.standard_normal(n))


def simulate_student_t(n, mu=0.0003, sigma=0.012, df=4, seed=0):
    """NULL 2: independent fat-tailed returns (Student-t scaled to the same std). Big outliers, still no regimes."""
    rng = np.random.default_rng(seed)
    t = rng.standard_t(df, n) * np.sqrt((df - 2) / df)
    return _frame(mu + sigma * t)


def simulate_garch(n, mu=0.0003, sigma=0.012, alpha=0.10, beta=0.88, seed=0):
    """NULL 3: GARCH(1,1). Volatility clusters smoothly (calm spells, wild spells) but there are NO discrete regimes.
    Real markets look much more like this than like a 2-state chain, so it is the important null."""
    rng = np.random.default_rng(seed)
    omega = sigma ** 2 * (1.0 - alpha - beta)
    var = sigma ** 2
    ret = np.empty(n)
    z = rng.standard_normal(n)
    for t in range(n):
        ret[t] = mu + np.sqrt(var) * z[t]
        var = omega + alpha * (ret[t] - mu) ** 2 + beta * var
    return _frame(ret)


def to_price(ret, start=100.0):
    """Turn daily LOG returns into a price path (start at 100)."""
    return start * np.exp(np.cumsum(np.asarray(ret, dtype=float)))


# Named scenarios used by the experiments. States are listed from calmest (lowest sigma) to wildest.
SCENARIOS = {
    # Two clearly different regimes: calm bull-ish vs turbulent bear-ish. Calm lasts ~50 days, turbulent ~20.
    "easy": dict(P=[[0.98, 0.02], [0.05, 0.95]], mu=[0.0006, -0.0010], sigma=[0.008, 0.022]),
    # Same idea with a small contrast: volatility 1.0% vs 1.4%, means almost equal. Realistic and hard.
    "hard": dict(P=[[0.99, 0.01], [0.02, 0.98]], mu=[0.0004, -0.0002], sigma=[0.010, 0.014]),
    # Bull / Sideways / Bear. Note bull and sideways have almost the SAME volatility, so they are hard to tell apart.
    "three": dict(P=[[0.97, 0.025, 0.005], [0.03, 0.95, 0.02], [0.05, 0.05, 0.90]],
                  mu=[0.0010, 0.0000, -0.0020], sigma=[0.008, 0.010, 0.022]),
}
