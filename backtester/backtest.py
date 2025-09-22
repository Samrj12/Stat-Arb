import numpy as np
import pandas as pd
import json, os

class SimpleBacktester:
    def __init__(self, df, entry_z=2.0, exit_z=0.5, fee=0.0005, slippage=0.01):
        # df must have columns: ts, x, y, beta (hedge ratio to apply), spread, z
        self.df = df.reset_index(drop=True).copy()
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.fee = fee  # proportion per trade (applied to notional)
        self.slippage = slippage  # fixed absolute slippage in price units
        self.position = 0.0  # net units of spread (positive => long y short x*beta)
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.cash = 0.0
        self.trades = []
        self.pnl_curve = []

    def step_trade(self, idx, target_pos):
        # target_pos is +1 (long spread) or -1 (short spread) or 0
        row = self.df.loc[idx]
        x = row['x']; y = row['y']; beta = row['beta']
        # define notional per leg = 1 unit of y, beta units of x
        # compute trade sizes needed
        cur_pos = self.position
        if cur_pos == target_pos:
            return  # no trade
        # close to target: for MVP we'll flip to exact target by executing delta
        delta = target_pos - cur_pos
        # execute at current prices with slippage and fees
        # assume buying/selling y and x simultaneously
        price_y = y + np.sign(delta) * self.slippage
        price_x = x - np.sign(delta) * self.slippage  # opposite sign for x leg for symmetry
        # update cash: selling y adds cash, buying y subtracts
        # For spread long: buy y, sell beta*x (long spread = y - beta*x)
        if delta == 1:  # move towards long spread: buy y, sell beta*x
            self.pos_y += 1.0
            self.pos_x -= beta
            self.cash -= price_y * 1.0
            self.cash += price_x * beta
            fee_cost = (abs(price_y)*1.0 + abs(price_x)*abs(beta)) * self.fee
        elif delta == -1:  # move towards short spread: sell y, buy beta*x
            self.pos_y -= 1.0
            self.pos_x += beta
            self.cash += price_y * 1.0
            self.cash -= price_x * beta
            fee_cost = (abs(price_y)*1.0 + abs(price_x)*abs(beta)) * self.fee
        elif target_pos == 0:  # flat: unwind existing pos
            # unwind based on current pos (could be -1 or +1)
            if cur_pos == 1:
                # sell y, buy beta*x
                self.pos_y -= 1.0
                self.pos_x += beta
                self.cash += price_y * 1.0
                self.cash -= price_x * beta
                fee_cost = (abs(price_y)*1.0 + abs(price_x)*abs(beta)) * self.fee
            elif cur_pos == -1:
                # buy y, sell beta*x
                self.pos_y += 1.0
                self.pos_x -= beta
                self.cash -= price_y * 1.0
                self.cash += price_x * beta
                fee_cost = (abs(price_y)*1.0 + abs(price_x)*abs(beta)) * self.fee
            else:
                fee_cost = 0.0
        else:
            fee_cost = 0.0
        self.cash -= fee_cost
        self.position = target_pos
        self.trades.append({'idx': int(idx), 'target': target_pos, 'cash': self.cash})

    def mark_to_market(self, idx):
        row = self.df.loc[idx]
        x = row['x']; y = row['y']
        mtm = self.cash + self.pos_y * y + self.pos_x * x
        self.pnl_curve.append(mtm)

    def run(self):
        n = len(self.df)
        for i in range(n):
            z = self.df.loc[i, 'z']
            if self.position == 0:
                if z > self.entry_z:
                    self.step_trade(i, -1)  # short spread
                elif z < -self.entry_z:
                    self.step_trade(i, 1)   # long spread
            elif self.position == 1:
                if abs(z) < self.exit_z:
                    self.step_trade(i, 0)
            elif self.position == -1:
                if abs(z) < self.exit_z:
                    self.step_trade(i, 0)
            self.mark_to_market(i)
        # metrics
        pnl = np.array(self.pnl_curve)
        ret = pnl[1:] - pnl[:-1] if len(pnl) > 1 else np.array([0.0])
        ann_factor = 252 * 6.5 * 3600  # placeholder seconds in trading year; not meaningful for synthetic sec data
        sharpe = (ret.mean() / (ret.std() + 1e-9)) * (ann_factor ** 0.5) if ret.std() > 0 else 0.0
        maxdd = float(np.max(np.maximum.accumulate(pnl) - pnl)) if len(pnl)>0 else 0.0
        metrics = {'final_mtm': float(pnl[-1]) if len(pnl)>0 else 0.0, 'sharpe': float(sharpe), 'max_drawdown': float(maxdd), 'trades': len(self.trades)}
        # save metrics
        os.makedirs('results', exist_ok=True)
        with open('results/metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        return metrics, self.pnl_curve, self.trades
