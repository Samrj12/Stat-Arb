import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, asdict
from enum import Enum
import json
import os
from datetime import datetime, timedelta


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass
class TradeExecution:
    timestamp: pd.Timestamp
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    commission: float
    slippage: float
    order_id: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        d = asdict(self)
        d['timestamp'] = self.timestamp.isoformat()
        d['side'] = self.side.value
        return d


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    avg_price: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    
    def update_position(self, trade: TradeExecution):
        """Update position with new trade."""
        old_quantity = self.quantity
        trade_quantity = trade.quantity if trade.side == OrderSide.BUY else -trade.quantity
        
        # Update average price for new position
        if (old_quantity >= 0 and trade_quantity > 0) or (old_quantity <= 0 and trade_quantity < 0):
            # Increasing position in same direction
            if abs(self.quantity + trade_quantity) > 1e-8:
                total_cost = old_quantity * self.avg_price + trade_quantity * trade.price
                self.avg_price = total_cost / (self.quantity + trade_quantity)
        elif old_quantity * trade_quantity < 0:
            # Reducing or flipping position
            if abs(old_quantity) >= abs(trade_quantity):
                # Reducing position - realize PnL
                realized_quantity = min(abs(old_quantity), abs(trade_quantity))
                if old_quantity > 0:  # Was long, selling
                    pnl_per_unit = trade.price - self.avg_price
                else:  # Was short, buying
                    pnl_per_unit = self.avg_price - trade.price
                self.realized_pnl += realized_quantity * pnl_per_unit
            else:
                # Flipping position
                # First, realize PnL on old position
                if old_quantity > 0:
                    self.realized_pnl += abs(old_quantity) * (trade.price - self.avg_price)
                else:
                    self.realized_pnl += abs(old_quantity) * (self.avg_price - trade.price)
                # Set new average price for remaining quantity
                self.avg_price = trade.price
        
        # Update quantity
        self.quantity += trade_quantity
        
    def mark_to_market(self, current_price: float):
        """Update unrealized PnL based on current market price."""
        if abs(self.quantity) > 1e-8:
            self.unrealized_pnl = self.quantity * (current_price - self.avg_price)
        else:
            self.unrealized_pnl = 0.0


class SlippageModel:
    """Advanced slippage model with market impact."""
    
    def __init__(self, base_slippage: float = 0.001, impact_factor: float = 0.0001,
                 volatility_factor: float = 0.5):
        """
        Initialize slippage model.
        
        Args:
            base_slippage: Base slippage as fraction of price
            impact_factor: Market impact factor
            volatility_factor: How much volatility affects slippage
        """
        self.base_slippage = base_slippage
        self.impact_factor = impact_factor
        self.volatility_factor = volatility_factor
        
    def calculate_slippage(self, symbol: str, side: OrderSide, quantity: float,
                         price: float, recent_volatility: float = 0.01) -> float:
        """
        Calculate slippage for a trade.
        
        Args:
            symbol: Trading symbol
            side: Order side
            quantity: Trade quantity
            price: Base price
            recent_volatility: Recent price volatility
            
        Returns:
            Slippage amount (signed)
        """
        # Base slippage
        base_slip = self.base_slippage * price
        
        # Market impact based on size
        impact_slip = self.impact_factor * abs(quantity) * price
        
        # Volatility component
        vol_slip = self.volatility_factor * recent_volatility * price
        
        total_slippage = base_slip + impact_slip + vol_slip
        
        # Apply direction (slippage always against the trader)
        if side == OrderSide.BUY:
            return total_slippage  # Pay more when buying
        else:
            return -total_slippage  # Receive less when selling


class CommissionModel:
    """Commission model with different fee structures."""
    
    def __init__(self, commission_type: str = "percentage", commission_rate: float = 0.001,
                 min_commission: float = 0.0, max_commission: float = float('inf')):
        """
        Initialize commission model.
        
        Args:
            commission_type: 'percentage', 'fixed', or 'tiered'
            commission_rate: Commission rate (percentage of notional or fixed amount)
            min_commission: Minimum commission per trade
            max_commission: Maximum commission per trade
        """
        self.commission_type = commission_type
        self.commission_rate = commission_rate
        self.min_commission = min_commission
        self.max_commission = max_commission
        
    def calculate_commission(self, quantity: float, price: float) -> float:
        """Calculate commission for a trade."""
        notional = abs(quantity * price)
        
        if self.commission_type == "percentage":
            commission = notional * self.commission_rate
        elif self.commission_type == "fixed":
            commission = self.commission_rate
        else:  # Default to percentage
            commission = notional * self.commission_rate
            
        # Apply limits
        commission = max(self.min_commission, min(self.max_commission, commission))
        
        return commission


class PerformanceMetrics:
    """Comprehensive performance metrics calculator."""
    
    @staticmethod
    def calculate_metrics(pnl_series: np.ndarray, timestamps: List[pd.Timestamp],
                         initial_capital: float = 100000) -> Dict:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            pnl_series: Array of cumulative PnL values
            timestamps: Corresponding timestamps
            initial_capital: Initial capital amount
            
        Returns:
            Dictionary of performance metrics
        """
        if len(pnl_series) == 0:
            return {"error": "Empty PnL series"}
            
        # Convert to pandas Series for easier calculations
        pnl_df = pd.DataFrame({
            'timestamp': timestamps,
            'pnl': pnl_series
        }).set_index('timestamp')
        
        # Calculate returns
        pnl_df['equity'] = initial_capital + pnl_df['pnl']
        pnl_df['returns'] = pnl_df['equity'].pct_change().fillna(0)
        
        # Basic metrics
        total_return = (pnl_df['equity'].iloc[-1] / initial_capital - 1) * 100
        final_pnl = pnl_series[-1]
        
        # Annualized return
        time_diff = timestamps[-1] - timestamps[0]
        years = time_diff.total_seconds() / (365.25 * 24 * 3600)
        if years > 0:
            annualized_return = ((pnl_df['equity'].iloc[-1] / initial_capital) ** (1/years) - 1) * 100
        else:
            annualized_return = 0
            
        # Volatility
        returns_std = pnl_df['returns'].std()
        annualized_volatility = returns_std * np.sqrt(252) * 100  # Assuming daily data
        
        # Sharpe ratio (assuming 0% risk-free rate)
        if returns_std > 0:
            sharpe_ratio = pnl_df['returns'].mean() / returns_std * np.sqrt(252)
        else:
            sharpe_ratio = 0
            
        # Maximum drawdown
        running_max = pnl_df['equity'].expanding().max()
        drawdown = (pnl_df['equity'] - running_max) / running_max * 100
        max_drawdown = drawdown.min()
        max_drawdown_duration = PerformanceMetrics._calculate_max_dd_duration(pnl_df['equity'])
        
        # Win rate and other trade-based metrics would need trade-level data
        # For now, calculate based on daily returns
        positive_returns = (pnl_df['returns'] > 0).sum()
        total_periods = len(pnl_df['returns'])
        win_rate = (positive_returns / total_periods * 100) if total_periods > 0 else 0
        
        # Calmar ratio
        calmar_ratio = (annualized_return / abs(max_drawdown)) if abs(max_drawdown) > 0 else 0
        
        # Sortino ratio
        negative_returns = pnl_df['returns'][pnl_df['returns'] < 0]
        if len(negative_returns) > 0:
            downside_deviation = negative_returns.std() * np.sqrt(252)
            sortino_ratio = (annualized_return / 100) / downside_deviation if downside_deviation > 0 else 0
        else:
            sortino_ratio = float('inf') if annualized_return > 0 else 0
        
        return {
            "total_return_pct": round(total_return, 2),
            "annualized_return_pct": round(annualized_return, 2),
            "annualized_volatility_pct": round(annualized_volatility, 2),
            "sharpe_ratio": round(sharpe_ratio, 3),
            "sortino_ratio": round(sortino_ratio, 3) if sortino_ratio != float('inf') else "Inf",
            "calmar_ratio": round(calmar_ratio, 3),
            "max_drawdown_pct": round(max_drawdown, 2),
            "max_drawdown_duration_days": max_drawdown_duration,
            "win_rate_pct": round(win_rate, 1),
            "final_pnl": round(final_pnl, 2),
            "final_equity": round(pnl_df['equity'].iloc[-1], 2),
            "total_periods": total_periods,
            "start_date": timestamps[0].strftime("%Y-%m-%d %H:%M:%S"),
            "end_date": timestamps[-1].strftime("%Y-%m-%d %H:%M:%S"),
            "duration_days": round(time_diff.total_seconds() / (24 * 3600), 1)
        }
    
    @staticmethod
    def _calculate_max_dd_duration(equity_series: pd.Series) -> int:
        """Calculate maximum drawdown duration in days."""
        running_max = equity_series.expanding().max()
        drawdown = equity_series < running_max
        
        # Find consecutive drawdown periods
        dd_periods = []
        current_period = 0
        
        for is_dd in drawdown:
            if is_dd:
                current_period += 1
            else:
                if current_period > 0:
                    dd_periods.append(current_period)
                current_period = 0
        
        # Don't forget the last period if it ended in drawdown
        if current_period > 0:
            dd_periods.append(current_period)
            
        return max(dd_periods) if dd_periods else 0


class ProfessionalBacktester:
    """
    Professional event-driven backtester with comprehensive features.
    """
    
    def __init__(self, initial_capital: float = 100000, 
                 slippage_model: Optional[SlippageModel] = None,
                 commission_model: Optional[CommissionModel] = None,
                 min_trade_size: float = 1.0,
                 max_position_size: float = float('inf')):
        """
        Initialize the backtester.
        
        Args:
            initial_capital: Starting capital
            slippage_model: Slippage model (default creates basic model)
            commission_model: Commission model (default creates basic model)
            min_trade_size: Minimum trade size
            max_position_size: Maximum position size
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Position] = {}
        
        # Models
        self.slippage_model = slippage_model or SlippageModel()
        self.commission_model = commission_model or CommissionModel()
        
        # Constraints
        self.min_trade_size = min_trade_size
        self.max_position_size = max_position_size
        
        # Tracking
        self.trades: List[TradeExecution] = []
        self.pnl_history: List[Dict] = []
        self.order_id_counter = 1
        
        # Volatility tracking for slippage
        self.price_history: Dict[str, List[float]] = {}
        
    def _generate_order_id(self) -> str:
        """Generate unique order ID."""
        order_id = f"ORDER_{self.order_id_counter:06d}"
        self.order_id_counter += 1
        return order_id
    
    def _calculate_volatility(self, symbol: str, lookback: int = 20) -> float:
        """Calculate recent volatility for slippage calculation."""
        if symbol not in self.price_history or len(self.price_history[symbol]) < 2:
            return 0.01  # Default volatility
            
        prices = np.array(self.price_history[symbol][-lookback:])
        if len(prices) < 2:
            return 0.01
            
        returns = np.diff(np.log(prices))
        return np.std(returns) if len(returns) > 0 else 0.01
    
    def _update_price_history(self, symbol: str, price: float):
        """Update price history for volatility calculation."""
        if symbol not in self.price_history:
            self.price_history[symbol] = []
        
        self.price_history[symbol].append(price)
        
        # Keep only last 50 prices
        if len(self.price_history[symbol]) > 50:
            self.price_history[symbol] = self.price_history[symbol][-50:]
    
    def execute_trade(self, timestamp: pd.Timestamp, symbol: str, side: OrderSide,
                     quantity: float, price: float) -> Optional[TradeExecution]:
        """
        Execute a trade with realistic costs and constraints.
        
        Args:
            timestamp: Trade timestamp
            symbol: Trading symbol
            side: Order side (BUY/SELL)
            quantity: Trade quantity
            price: Base price
            
        Returns:
            TradeExecution object if successful, None if trade rejected
        """
        # Check minimum trade size
        if abs(quantity) < self.min_trade_size:
            return None
            
        # Update price history
        self._update_price_history(symbol, price)
        
        # Calculate slippage
        recent_vol = self._calculate_volatility(symbol)
        slippage = self.slippage_model.calculate_slippage(symbol, side, quantity, price, recent_vol)
        
        # Calculate execution price
        execution_price = price + slippage
        
        # Calculate commission
        commission = self.commission_model.calculate_commission(quantity, execution_price)
        
        # Check if we have enough cash (for buys)
        trade_value = abs(quantity * execution_price)
        if side == OrderSide.BUY and (trade_value + commission) > self.cash:
            # Insufficient cash
            return None
        
        # Check position limits
        if symbol in self.positions:
            current_pos = self.positions[symbol].quantity
        else:
            current_pos = 0
            
        trade_quantity = quantity if side == OrderSide.BUY else -quantity
        new_position_size = abs(current_pos + trade_quantity)
        
        if new_position_size > self.max_position_size:
            return None
            
        # Execute the trade
        order_id = self._generate_order_id()
        
        trade = TradeExecution(
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=execution_price,
            commission=commission,
            slippage=slippage,
            order_id=order_id
        )
        
        # Update cash
        if side == OrderSide.BUY:
            self.cash -= (trade_value + commission)
        else:
            self.cash += (trade_value - commission)
            
        # Update position
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
            
        self.positions[symbol].update_position(trade)
        
        # Record trade
        self.trades.append(trade)
        
        return trade
    
    def mark_to_market(self, timestamp: pd.Timestamp, prices: Dict[str, float]):
        """
        Mark all positions to market and record PnL snapshot.
        
        Args:
            timestamp: Current timestamp
            prices: Dictionary of current prices {symbol: price}
        """
        total_unrealized = 0
        total_realized = 0
        position_values = {}
        
        for symbol, position in self.positions.items():
            if symbol in prices:
                position.mark_to_market(prices[symbol])
                total_unrealized += position.unrealized_pnl
                total_realized += position.realized_pnl
                
                position_values[symbol] = {
                    "quantity": position.quantity,
                    "avg_price": position.avg_price,
                    "current_price": prices[symbol],
                    "unrealized_pnl": position.unrealized_pnl,
                    "realized_pnl": position.realized_pnl,
                    "market_value": position.quantity * prices[symbol]
                }
        
        # Calculate total equity
        total_pnl = total_realized + total_unrealized
        total_equity = self.initial_capital + total_pnl
        
        pnl_snapshot = {
            "timestamp": timestamp.isoformat(),
            "cash": self.cash,
            "total_realized_pnl": total_realized,
            "total_unrealized_pnl": total_unrealized,
            "total_pnl": total_pnl,
            "total_equity": total_equity,
            "positions": position_values
        }
        
        self.pnl_history.append(pnl_snapshot)
    
    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics."""
        if not self.pnl_history:
            return {"error": "No PnL history available"}
            
        # Extract PnL series and timestamps
        pnl_values = [snapshot["total_pnl"] for snapshot in self.pnl_history]
        timestamps = [pd.Timestamp(snapshot["timestamp"]) for snapshot in self.pnl_history]
        
        return PerformanceMetrics.calculate_metrics(np.array(pnl_values), timestamps, self.initial_capital)
    
    def get_trade_summary(self) -> Dict:
        """Get summary of all trades."""
        if not self.trades:
            return {"total_trades": 0}
            
        # Convert trades to DataFrame for analysis
        trade_data = []
        for trade in self.trades:
            trade_data.append({
                "timestamp": trade.timestamp,
                "symbol": trade.symbol,
                "side": trade.side.value,
                "quantity": trade.quantity,
                "price": trade.price,
                "commission": trade.commission,
                "slippage": trade.slippage,
                "notional": trade.quantity * trade.price
            })
        
        trade_df = pd.DataFrame(trade_data)
        
        return {
            "total_trades": len(self.trades),
            "total_commission": trade_df["commission"].sum(),
            "total_slippage": trade_df["slippage"].sum(),
            "total_notional": trade_df["notional"].sum(),
            "avg_trade_size": trade_df["notional"].mean(),
            "trades_per_symbol": trade_df["symbol"].value_counts().to_dict(),
            "buy_sell_ratio": len(trade_df[trade_df["side"] == "BUY"]) / len(trade_df[trade_df["side"] == "SELL"]) if len(trade_df[trade_df["side"] == "SELL"]) > 0 else float('inf')
        }
    
    def save_results(self, output_dir: str = "results"):
        """Save all results to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save performance metrics
        metrics = self.get_performance_metrics()
        with open(f"{output_dir}/performance_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
            
        # Save trade summary
        trade_summary = self.get_trade_summary()
        with open(f"{output_dir}/trade_summary.json", "w") as f:
            json.dump(trade_summary, f, indent=2)
            
        # Save detailed trades
        trades_data = [trade.to_dict() for trade in self.trades]
        with open(f"{output_dir}/detailed_trades.json", "w") as f:
            json.dump(trades_data, f, indent=2)
            
        # Save PnL history
        with open(f"{output_dir}/pnl_history.json", "w") as f:
            json.dump(self.pnl_history, f, indent=2)
            
        # Save PnL history as CSV for easy analysis
        if self.pnl_history:
            pnl_df = pd.DataFrame(self.pnl_history)
            pnl_df.to_csv(f"{output_dir}/pnl_history.csv", index=False)
            
        print(f"Results saved to {output_dir}/")


if __name__ == "__main__":
    print("=== Professional Backtester ===")
    
    slippage_model = SlippageModel(base_slippage=0.0005, impact_factor=0.0001)
    commission_model = CommissionModel(commission_type="percentage", commission_rate=0.001)
    
    backtester = ProfessionalBacktester(
        initial_capital=100000,
        slippage_model=slippage_model,
        commission_model=commission_model,
        min_trade_size=0.01
    )
    
    # Simulate some trades
    import pandas as pd
    
    base_time = pd.Timestamp.now()
    
    # Simulate buying and selling
    for i in range(10):
        timestamp = base_time + pd.Timedelta(minutes=i)
        
        if i % 2 == 0:
            # Buy
            trade = backtester.execute_trade(
                timestamp=timestamp,
                symbol="BTC",
                side=OrderSide.BUY,
                quantity=0.1,
                price=50000 + np.random.normal(0, 100)
            )
        else:
            # Sell
            trade = backtester.execute_trade(
                timestamp=timestamp,
                symbol="BTC",
                side=OrderSide.SELL,
                quantity=0.1,
                price=50000 + np.random.normal(0, 100)
            )
            
        # Mark to market
        backtester.mark_to_market(timestamp, {"BTC": 50000 + np.random.normal(0, 100)})
    
    # Get results
    metrics = backtester.get_performance_metrics()
    trade_summary = backtester.get_trade_summary()
    
    print("Performance Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
        
    print("\nTrade Summary:")
    for key, value in trade_summary.items():
        print(f"  {key}: {value}")
        
    # Save results
    backtester.save_results()