from data.synthetic import generate_cointegrated_series
from research.signals import ols_hedge_ratio, RLSHedge, rolling_zscore
from backtester.backtest import SimpleBacktester
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json, os

def run_demo(n=2000):
    df = generate_cointegrated_series(n=n)
    x = df['x'].values
    y = df['y'].values
    # OLS hedge
    beta_ols, intercept = ols_hedge_ratio(x, y)
    df['beta_ols'] = beta_ols
    df['spread_ols'] = y - (beta_ols * x + intercept)
    df['z_ols'] = rolling_zscore(df['spread_ols'], window=60)

    # RLS dynamic hedge
    rls = RLSHedge()
    betas = []
    intercepts = []
    for xi, yi in zip(x, y):
        theta, err = rls.update(xi, yi)
        betas.append(theta[0]); intercepts.append(theta[1])
    df['beta_rls'] = betas
    df['spread_rls'] = df['y'] - (df['beta_rls'] * df['x'] + intercepts)
    df['z_rls'] = rolling_zscore(df['spread_rls'], window=60)

    # Backtest OLS
    df_ols = df.copy()
    df_ols['beta'] = df_ols['beta_ols']
    df_ols['spread'] = df_ols['spread_ols']
    df_ols['z'] = df_ols['z_ols']
    bt1 = SimpleBacktester(df_ols, entry_z=2.0, exit_z=0.5, fee=0.0005, slippage=0.01)
    metrics_ols, pnl_ols, trades_ols = bt1.run()

    # Backtest RLS
    df_rls = df.copy()
    df_rls['beta'] = df_rls['beta_rls']
    df_rls['spread'] = df_rls['spread_rls']
    df_rls['z'] = df_rls['z_rls']
    bt2 = SimpleBacktester(df_rls, entry_z=2.0, exit_z=0.5, fee=0.0005, slippage=0.01)
    metrics_rls, pnl_rls, trades_rls = bt2.run()

    print('OLS metrics:', metrics_ols)
    print('RLS metrics:', metrics_rls)
    os.makedirs('results', exist_ok=True)
    # simple plots
    plt.figure(figsize=(8,3))
    plt.plot(pnl_ols, label='OLS MTM')
    plt.plot(pnl_rls, label='RLS MTM')
    plt.legend()
    plt.title('MVP Stat-Arb: MTM OLS vs RLS')
    plt.savefig('results/pnl_compare.png')
    with open('results/summary.txt', 'w') as f:
        f.write('OLS metrics:\n' + str(metrics_ols) + '\nRLS metrics:\n' + str(metrics_rls))
    print('Saved results to results/pnl_compare.png and results/summary.txt')

if __name__ == '__main__':
    run_demo(2000)
