import numpy as np
import pandas as pd
from scipy import stats

def ols_hedge_ratio(x, y):
    # simple OLS slope (no intercept) or with intercept if desired
    # We'll compute slope via linear regression y = beta * x + eps (with intercept)
    X = np.vstack([x, np.ones_like(x)]).T
    beta, intercept = np.linalg.lstsq(X, y, rcond=None)[0]
    return beta, intercept

class RLSHedge:
    """Recursive Least Squares estimator for dynamic hedge ratio (beta and intercept).
    Implements a standard RLS with forgetting factor lambda (0 < lambda <= 1).
    State theta = [beta, intercept]."""
    def __init__(self, n_dim=2, lam=0.999, delta=1e3):
        self.lam = lam
        # P is covariance matrix (n_dim x n_dim)
        self.P = np.eye(n_dim) * delta
        self.theta = np.zeros(n_dim)  # [beta, intercept]

    def update(self, x_t, y_t):
        # x_t is scalar; build regressor [x_t, 1]
        phi = np.array([x_t, 1.0])
        Pphi = self.P.dot(phi)
        denom = self.lam + phi.dot(Pphi)
        K = Pphi / denom
        y_pred = phi.dot(self.theta)
        err = y_t - y_pred
        self.theta = self.theta + K * err
        # update covariance
        self.P = (self.P - np.outer(K, phi).dot(self.P)) / self.lam
        return self.theta.copy(), err

    def reset(self, delta=1e3):
        self.P = np.eye(2) * delta
        self.theta = np.zeros(2)

def rolling_zscore(spread, window=60):
    # spread: pd.Series or np.array; compute rolling mean/std and zscore
    s = pd.Series(spread)
    mu = s.rolling(window=window, min_periods=1).mean()
    sigma = s.rolling(window=window, min_periods=1).std().replace(0, 1e-8)
    z = (s - mu) / sigma
    return z.values
