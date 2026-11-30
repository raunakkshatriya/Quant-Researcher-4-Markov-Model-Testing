"""A small Gaussian hidden Markov model written in plain numpy (no hmmlearn, so nothing can fail to install).

Model: hidden state S_t in {0..K-1} follows a Markov chain with transition matrix A.
       return_t | S_t = k  ~  Normal(mu[k], sigma[k]^2).
States are always sorted from calmest (smallest sigma) to wildest, which fixes the 'label switching' problem.

Everything works on a BATCH of series at once (shape (B, T)): a single series is just B = 1. This lets the Monte Carlo
experiments fit many simulated series in one go.

THE LOOKAHEAD RULE: `filter_probs` uses only returns up to day t to say P(state_t). `smooth_probs` uses the WHOLE series
and is for diagnostics only; it must never feed a signal.
"""
import numpy as np
import pandas as pd

SQRT2PI = np.sqrt(2.0 * np.pi)
TINY = 1e-300


def _emission(X, mu, sg):
    """b[b, t, k] = Normal density of X[b, t] under state k. X (B,T), mu and sg (B,K)."""
    z = (X[:, :, None] - mu[:, None, :]) / sg[:, None, :]
    return np.maximum(np.exp(-0.5 * z * z) / (sg[:, None, :] * SQRT2PI), TINY)


def _forward(b, pi, A):
    B, T, K = b.shape
    alpha = np.empty((B, T, K))
    c = np.empty((B, T))
    a = pi * b[:, 0]
    c[:, 0] = a.sum(1)
    alpha[:, 0] = a / c[:, 0, None]
    for t in range(1, T):
        a = np.matmul(alpha[:, t - 1, None, :], A)[:, 0, :] * b[:, t]
        c[:, t] = a.sum(1)
        alpha[:, t] = a / c[:, t, None]
    return alpha, c


def _backward(b, A, c):
    B, T, K = b.shape
    beta = np.empty((B, T, K))
    beta[:, -1] = 1.0
    for t in range(T - 2, -1, -1):
        v = b[:, t + 1] * beta[:, t + 1]
        beta[:, t] = np.matmul(A, v[:, :, None])[:, :, 0] / c[:, t + 1, None]
    return beta


def stationary(A, iters=500):
    """Long-run state shares for a batch of transition matrices A (B,K,K). Returns (B,K)."""
    B, K, _ = A.shape
    pi = np.full((B, K), 1.0 / K)
    for _ in range(iters):
        pi = np.matmul(pi[:, None, :], A)[:, 0, :]
    return pi / pi.sum(1, keepdims=True)


def _order_by_sigma(pi, A, mu, sg):
    o = np.argsort(sg, axis=1)
    take = lambda arr: np.take_along_axis(arr, o, axis=1)
    A2 = np.take_along_axis(np.take_along_axis(A, o[:, :, None], axis=1), o[:, None, :], axis=2)
    return take(pi), A2, take(mu), take(sg)


def n_params(K):
    """Number of free parameters, used for BIC: K*(K-1) transition probabilities + 2K emission numbers (mean and std
    per state) + (K-1) initial probabilities = K^2 + 2K - 1."""
    return K * K + 2 * K - 1


def fit_hmm_batch(X, K, n_restarts=3, max_iter=150, tol=1e-5, seed=0):
    """Fit a K-state Gaussian HMM to each row of X (S, T) by Baum-Welch (EM), keeping the best of n_restarts random starts.

    Returns a dict of arrays, one entry per series: pi (S,K), A (S,K,K), mu (S,K), sigma (S,K), loglik (S,), bic (S,),
    plus n_obs and K and `loglik_path` (iterations, S*restarts) for checking that EM never goes downhill."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    S, T = X.shape
    if K == 1:
        mu = X.mean(1, keepdims=True)
        sg = np.maximum(X.std(1, keepdims=True), 1e-8)
        ll = (-0.5 * ((X - mu) / sg) ** 2 - np.log(sg * SQRT2PI)).sum(1)
        return dict(K=1, n_obs=T, pi=np.ones((S, 1)), A=np.ones((S, 1, 1)), mu=mu, sigma=sg,
                    loglik=ll, bic=-2 * ll + n_params(1) * np.log(T), loglik_path=np.empty((0, S)))
    rng = np.random.default_rng(seed)
    R = n_restarts
    XB = np.repeat(X, R, axis=0)                              # (S*R, T): every series repeated R times
    B = S * R
    sd, mean = XB.std(1, keepdims=True), XB.mean(1, keepdims=True)
    rid = np.tile(np.arange(R), S)[:, None]                   # restart number of each batch row
    jitter = (rid > 0).astype(float)
    spread = np.linspace(np.log(0.5), np.log(1.8), K)[None, :]
    sg = np.sort(sd * np.exp(spread + jitter * rng.normal(0, 0.25, (B, K))), axis=1)
    mu = mean + jitter * 0.1 * sd * rng.normal(0, 1, (B, K))
    A = np.full((B, K, K), 0.1 / (K - 1))
    A[:, np.arange(K), np.arange(K)] = 0.9
    pi = np.full((B, K), 1.0 / K)
    floor = 0.05 * sd
    path = []
    for it in range(max_iter):
        b = _emission(XB, mu, sg)
        alpha, c = _forward(b, pi, A)
        ll = np.log(c).sum(1)
        path.append(ll)
        if it > 0 and np.max(np.abs(ll - path[-2])) < tol * 1.0:
            break
        beta = _backward(b, A, c)
        gamma = alpha * beta
        gamma /= gamma.sum(2, keepdims=True)
        xi = A * np.matmul(alpha[:, :-1].transpose(0, 2, 1), b[:, 1:] * beta[:, 1:] / c[:, 1:, None])
        A = np.maximum(xi / np.maximum(xi.sum(2, keepdims=True), TINY), 1e-6)
        A /= A.sum(2, keepdims=True)
        pi = gamma[:, 0]
        w = np.maximum(gamma.sum(1), TINY)
        mu = (gamma * XB[:, :, None]).sum(1) / w
        var = (gamma * (XB[:, :, None] - mu[:, None, :]) ** 2).sum(1) / w
        sg = np.sqrt(np.maximum(var, floor ** 2))
    ll = path[-1]
    best = np.array([s * R + int(np.argmax(ll[s * R:(s + 1) * R])) for s in range(S)])
    pi, A, mu, sg = _order_by_sigma(pi[best], A[best], mu[best], sg[best])
    ll_best = ll[best]
    return dict(K=K, n_obs=T, pi=pi, A=A, mu=mu, sigma=sg, loglik=ll_best,
                bic=-2 * ll_best + n_params(K) * np.log(T), loglik_path=np.array(path))


def fit_hmm(x, K, **kwargs):
    """Fit ONE series (1-D array or pandas Series). Returns a dict with one parameter set (no leading batch axis)."""
    out = fit_hmm_batch(np.asarray(x, dtype=float)[None, :], K, **kwargs)
    return {k: (v[0] if isinstance(v, np.ndarray) and v.ndim >= 1 and k != "loglik_path" else v) for k, v in out.items()}


def _as_batch(params):
    """Accept a batch dict (arrays with leading axis) or a single-series dict; always return batch arrays."""
    A = np.asarray(params["A"], float)
    if A.ndim == 2:
        return (np.asarray(params["mu"], float)[None], np.asarray(params["sigma"], float)[None], A[None])
    return np.asarray(params["mu"], float), np.asarray(params["sigma"], float), A


def filter_probs(X, params):
    """FILTERED state probabilities P(S_t | returns up to and including day t), using FROZEN parameters.
    Uses only past and present data, so it is safe in a backtest. The starting belief is the model's long-run state shares.
    X: (T,) array/Series or (S,T) array. Returns an array (S,T,K) for 2-D input, or a DataFrame (T,K) for 1-D input."""
    one_d = np.ndim(X) == 1
    Xa = np.atleast_2d(np.asarray(X, dtype=float))
    mu, sg, A = _as_batch(params)
    if A.shape[0] == 1 and Xa.shape[0] > 1:
        mu, sg, A = (np.repeat(a, Xa.shape[0], axis=0) for a in (mu, sg, A))
    b = _emission(Xa, mu, sg)
    alpha, _ = _forward(b, stationary(A), A)
    if not one_d:
        return alpha
    cols = [f"p_{k}" for k in range(alpha.shape[2])]
    index = X.index if isinstance(X, pd.Series) else None
    return pd.DataFrame(alpha[0], index=index, columns=cols)


def smooth_probs(X, params):
    """SMOOTHED probabilities P(S_t | the WHOLE series). Uses the future. DIAGNOSTIC ONLY, never for a signal. Shape as filter_probs."""
    one_d = np.ndim(X) == 1
    Xa = np.atleast_2d(np.asarray(X, dtype=float))
    mu, sg, A = _as_batch(params)
    if A.shape[0] == 1 and Xa.shape[0] > 1:
        mu, sg, A = (np.repeat(a, Xa.shape[0], axis=0) for a in (mu, sg, A))
    b = _emission(Xa, mu, sg)
    alpha, c = _forward(b, stationary(A), A)
    gamma = alpha * _backward(b, A, c)
    gamma /= gamma.sum(2, keepdims=True)
    return pd.DataFrame(gamma[0], columns=[f"p_{k}" for k in range(gamma.shape[2])]) if one_d else gamma


def next_state_probs(filtered, params):
    """P(S_{t+1} | data up to t) = filtered_t @ A. Works on (S,T,K) arrays or a (T,K) DataFrame."""
    mu, sg, A = _as_batch(params)
    if isinstance(filtered, pd.DataFrame):
        return pd.DataFrame(filtered.to_numpy() @ A[0], index=filtered.index, columns=filtered.columns)
    return np.matmul(filtered, A[:, None, :, :]) if A.shape[0] == 1 else np.einsum("stk,skj->stj", filtered, A)


def forecast_next_return(next_probs, params):
    """The forecast of tomorrow's return as a MIXTURE of the per-state normals, weighted by next_probs.
    Returns (expected_return, std) arrays with the shape of next_probs without its last axis."""
    mu, sg, _ = _as_batch(params)
    p = np.asarray(next_probs, dtype=float)
    if p.ndim == 2:
        m, s = mu[0], sg[0]
        mean = p @ m
        var = p @ (s ** 2 + m ** 2) - mean ** 2
    else:
        mean = (p * mu[:, None, :]).sum(2)
        var = (p * (sg[:, None, :] ** 2 + mu[:, None, :] ** 2)).sum(2) - mean ** 2
    return mean, np.sqrt(np.maximum(var, 0.0))


def mixture_logpdf(x, next_probs, params):
    """Log-likelihood of realised returns x under the mixture forecast. Same shapes as forecast_next_return."""
    mu, sg, _ = _as_batch(params)
    p = np.asarray(next_probs, dtype=float)
    x = np.asarray(x, dtype=float)
    if p.ndim == 2:
        dens = np.exp(-0.5 * ((x[:, None] - mu[0]) / sg[0]) ** 2) / (sg[0] * SQRT2PI)
        return np.log(np.maximum((p * dens).sum(1), TINY))
    dens = np.exp(-0.5 * ((x[:, :, None] - mu[:, None, :]) / sg[:, None, :]) ** 2) / (sg[:, None, :] * SQRT2PI)
    return np.log(np.maximum((p * dens).sum(2), TINY))
