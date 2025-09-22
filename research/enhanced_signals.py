import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from typing import Tuple, Dict, Optional, List


def ols_hedge_ratio(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    X = np.vstack([x, np.ones_like(x)]).T
    beta, intercept = np.linalg.lstsq(X, y, rcond=None)[0]
    return beta, intercept


def tls_hedge_ratio(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    # Center the data
    x_mean, y_mean = np.mean(x), np.mean(y)
    x_c, y_c = x - x_mean, y - y_mean
    
    # Compute covariance matrix
    cov_matrix = np.cov(x_c, y_c)
    
    # Eigenvalue decomposition
    eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
    
    # The first principal component gives us the slope
    pc1 = eigenvecs[:, np.argmax(eigenvals)]
    beta = pc1[1] / pc1[0] if abs(pc1[0]) > 1e-10 else np.inf
    
    # Compute intercept
    intercept = y_mean - beta * x_mean
    
    return beta, intercept


class RLSHedge:
    
    def __init__(self, n_dim: int = 2, lam: float = 0.999, delta: float = 1e3, 
                 adaptive: bool = True):
        self.n_dim = n_dim
        self.lam = lam
        self.lam_initial = lam
        self.delta = delta
        self.adaptive = adaptive
        
        self.reset()
        
        self.prediction_errors = []
        self.error_window = 50
        
    def reset(self, delta: Optional[float] = None):
        if delta is not None:
            self.delta = delta
        self.P = np.eye(self.n_dim) * self.delta
        self.theta = np.zeros(self.n_dim)
        self.prediction_errors = []
        
    def update(self, x_t: float, y_t: float) -> Tuple[np.ndarray, float]:
        phi = np.array([x_t, 1.0])
        
        y_pred = phi.dot(self.theta)
        err = y_t - y_pred
        
        self.prediction_errors.append(abs(err))
        if len(self.prediction_errors) > self.error_window:
            self.prediction_errors.pop(0)
            
        if self.adaptive and len(self.prediction_errors) > 10:
            recent_errors = np.array(self.prediction_errors[-10:])
            older_errors = np.array(self.prediction_errors[:-10]) if len(self.prediction_errors) > 10 else recent_errors
            
            # If recent errors are increasing, decrease lambda (forget more)
            if np.mean(recent_errors) > 1.2 * np.mean(older_errors):
                self.lam = max(0.95, self.lam * 0.999)
            else:
                self.lam = min(self.lam_initial, self.lam * 1.001)
        
        Pphi = self.P.dot(phi)
        denom = self.lam + phi.dot(Pphi)
        K = Pphi / denom
        
        self.theta = self.theta + K * err
        
        I_KphiT = np.eye(self.n_dim) - np.outer(K, phi)
        self.P = I_KphiT.dot(self.P).dot(I_KphiT.T) / self.lam + np.outer(K, K) * denom / self.lam
        
        return self.theta.copy(), err
    
    def get_confidence_bounds(self, x_val: float, confidence: float = 0.95) -> Tuple[float, float]:
        phi = np.array([x_val, 1.0])
        y_pred = phi.dot(self.theta)
        
        pred_var = phi.dot(self.P).dot(phi)
        pred_std = np.sqrt(pred_var)
        
        z_score = stats.norm.ppf((1 + confidence) / 2)
        lower = y_pred - z_score * pred_std
        upper = y_pred + z_score * pred_std
        
        return lower, upper


class KalmanHedgeFilter:
    
    def __init__(self, process_noise: float = 1e-6, measurement_noise: float = 1e-2):
        self.Q = np.array([[process_noise, 0], [0, process_noise]])  # Process noise
        self.R = measurement_noise 
        
        self.x = np.array([1.0, 0.0])  # Initial state estimate
        self.P = np.eye(2) * 1.0       # Initial covariance matrix
        
        self.F = np.eye(2)
        
        self.states = []
        self.innovations = []
        
    def predict(self):
        self.x = self.F.dot(self.x)
        
        # Covariance prediction: P_k|k-1 = F * P_k-1|k-1 * F^T + Q
        self.P = self.F.dot(self.P).dot(self.F.T) + self.Q
        
    def update(self, x_obs: float, y_obs: float) -> Tuple[np.ndarray, float]:
        H = np.array([[x_obs, 1.0]])
        
        # Innovation
        y_pred = H.dot(self.x)[0]
        innovation = y_obs - y_pred
        
        S = H.dot(self.P).dot(H.T) + self.R
        S_scalar = S[0, 0]  # Convert to scalar
        
        # Kalman gain
        K = self.P.dot(H.T) / S_scalar
        K = K.flatten()  # Convert to 1D array
        
        # State update
        self.x = self.x + K * innovation
        
        I_KH = np.eye(2) - np.outer(K, H.flatten())
        self.P = I_KH.dot(self.P)
        
        self.states.append(self.x.copy())
        self.innovations.append(innovation)
        
        return self.x.copy(), innovation
    
    def step(self, x_obs: float, y_obs: float) -> Tuple[np.ndarray, float]:
        self.predict()
        return self.update(x_obs, y_obs)


class DynamicZScore:
    
    def __init__(self, base_window: int = 60, min_window: int = 30, 
                 max_window: int = 200, volatility_lookback: int = 20):
        self.base_window = base_window
        self.min_window = min_window
        self.max_window = max_window
        self.volatility_lookback = volatility_lookback
        
    def compute_adaptive_window(self, spread: pd.Series, idx: int) -> int:
        if idx < self.volatility_lookback:
            return self.base_window
            
        start_idx = max(0, idx - self.volatility_lookback)
        recent_spread = spread.iloc[start_idx:idx+1]
        
        volatility = recent_spread.std()
        
        long_start = max(0, idx - self.base_window)
        long_spread = spread.iloc[long_start:idx+1]
        long_vol = long_spread.std()
        
        if long_vol > 0:
            vol_ratio = volatility / long_vol
            
            # If volatility is high, use smaller window (more responsive)
            # If volatility is low, use larger window (more stable)
            if vol_ratio > 1.5:
                window_size = max(self.min_window, int(self.base_window * 0.7))
            elif vol_ratio < 0.7:
                window_size = min(self.max_window, int(self.base_window * 1.3))
            else:
                window_size = self.base_window
        else:
            window_size = self.base_window
            
        return window_size
    
    def rolling_zscore_adaptive(self, spread: pd.Series) -> np.ndarray:
        n = len(spread)
        z_scores = np.zeros(n)
        
        for i in range(n):
            window_size = self.compute_adaptive_window(spread, i)
            start_idx = max(0, i - window_size + 1)
            
            window_data = spread.iloc[start_idx:i+1]
            
            if len(window_data) > 1:
                mean_val = window_data.mean()
                std_val = window_data.std()
                
                if std_val > 1e-8:
                    z_scores[i] = (spread.iloc[i] - mean_val) / std_val
                else:
                    z_scores[i] = 0.0
            else:
                z_scores[i] = 0.0
                
        return z_scores


def rolling_zscore(spread: pd.Series, window: int = 60) -> np.ndarray:
    s = pd.Series(spread)
    mu = s.rolling(window=window, min_periods=1).mean()
    sigma = s.rolling(window=window, min_periods=1).std().replace(0, 1e-8)
    z = (s - mu) / sigma
    return z.values


class SecondaryFeatures:
    
    @staticmethod
    def momentum_feature(prices: pd.Series, window: int = 10) -> np.ndarray:
        return (prices / prices.shift(window) - 1).fillna(0).values
    
    @staticmethod
    def volatility_adjusted_spread(spread: pd.Series, volatility_window: int = 20) -> np.ndarray:
        vol = spread.rolling(window=volatility_window, min_periods=1).std()
        vol = vol.replace(0, vol.mean())  # Replace zeros with mean volatility
        return (spread / vol).fillna(0).values
    
    @staticmethod
    def mean_reversion_probability(z_scores: np.ndarray, lookback: int = 50) -> np.ndarray:
        n = len(z_scores)
        probabilities = np.zeros(n)
        
        for i in range(lookback, n):
            historical_z = z_scores[i-lookback:i]
            
            reversion_count = 0
            extreme_count = 0
            
            for j in range(len(historical_z) - 5):
                if abs(historical_z[j]) > 1.5:  # Extreme z-score
                    extreme_count += 1
                    future_z = historical_z[j+1:j+6]
                    if any(abs(z) < 0.5 for z in future_z):
                        reversion_count += 1
            
            if extreme_count > 0:
                probabilities[i] = reversion_count / extreme_count
            else:
                probabilities[i] = 0.5  # Neutral probability
                
        # Fill initial values with overall average
        if probabilities[lookback:].size > 0:
            avg_prob = np.mean(probabilities[lookback:])
            probabilities[:lookback] = avg_prob
            
        return probabilities
    
    @staticmethod
    def regime_detection(spread: pd.Series, window: int = 100) -> np.ndarray:
        vol = spread.rolling(window=window, min_periods=1).std()
        vol_median = vol.median()
        
        regimes = (vol > vol_median).astype(int)
        return regimes.values


def compute_enhanced_signals(df: pd.DataFrame, method: str = "rls", 
                           adaptive_window: bool = True, 
                           include_secondary: bool = True) -> pd.DataFrame:
    df = df.copy()
    x, y = df['x'].values, df['y'].values
    
    # Compute hedge ratio
    if method == "ols":
        beta, intercept = ols_hedge_ratio(x, y)
        df['beta'] = beta
        df['intercept'] = intercept
        
    elif method == "tls":
        beta, intercept = tls_hedge_ratio(x, y)
        df['beta'] = beta
        df['intercept'] = intercept
        
    elif method == "rls":
        rls = RLSHedge(adaptive=True)
        betas, intercepts = [], []
        
        for xi, yi in zip(x, y):
            theta, _ = rls.update(xi, yi)
            betas.append(theta[0])
            intercepts.append(theta[1])
            
        df['beta'] = betas
        df['intercept'] = intercepts
        
    elif method == "kalman":
        kf = KalmanHedgeFilter()
        betas, intercepts = [], []
        
        for xi, yi in zip(x, y):
            state, _ = kf.step(xi, yi)
            betas.append(state[0])
            intercepts.append(state[1])
            
        df['beta'] = betas
        df['intercept'] = intercepts
        
    # Compute spread
    df['spread'] = df['y'] - (df['beta'] * df['x'] + df['intercept'])

    if adaptive_window:
        dynamic_z = DynamicZScore()
        df['z'] = dynamic_z.rolling_zscore_adaptive(df['spread'])
    else:
        df['z'] = rolling_zscore(df['spread'], window=60)
    
    if include_secondary:
        sf = SecondaryFeatures()
        
        df['momentum_x'] = sf.momentum_feature(df['x'], window=10)
        df['momentum_y'] = sf.momentum_feature(df['y'], window=10)
        df['momentum_spread'] = sf.momentum_feature(df['spread'], window=5)
        
        df['vol_adj_spread'] = sf.volatility_adjusted_spread(df['spread'])
        
        df['mean_rev_prob'] = sf.mean_reversion_probability(df['z'].values)
        
        df['regime'] = sf.regime_detection(df['spread'])
        
    return df


if __name__ == "__main__":
    print("=== Enhanced Signal Generation ===")
    
    from data.synthetic import generate_cointegrated_series
    
    df = generate_cointegrated_series(n=1000)
    methods = ['ols', 'rls', 'kalman', 'tls']
    
    for method in methods:
        print(f"\nTesting {method.upper()} method...")
        df_enhanced = compute_enhanced_signals(df, method=method)
        
        print(f"Mean z-score: {df_enhanced['z'].mean():.3f}")
        print(f"Z-score std: {df_enhanced['z'].std():.3f}")
        print(f"Mean reversion prob: {df_enhanced['mean_rev_prob'].mean():.3f}")
        
        extreme_z = np.abs(df_enhanced['z']) > 2
        print(f"Extreme z-scores (>2): {extreme_z.sum()}/{len(df)} ({100*extreme_z.mean():.1f}%)")