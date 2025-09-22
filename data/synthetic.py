import numpy as np
import pandas as pd

def generate_cointegrated_series(n=1000, seed=42, sigma_x=0.5, sigma_e=0.1):
    np.random.seed(seed)
    # generate x as random walk
    x = np.cumsum(np.random.normal(0, sigma_x, size=n)) + 100.0
    # true hedge ratio beta, and cointegrating residual e as AR(1)
    beta = 1.2
    e = np.zeros(n)
    phi = 0.98
    for t in range(1, n):
        e[t] = phi*e[t-1] + np.random.normal(0, sigma_e)
    y = beta * x + e
    times = pd.date_range("2025-01-01", periods=n, freq='S')  # synthetic seconds
    df = pd.DataFrame({'ts': times, 'x': x, 'y': y})
    return df
