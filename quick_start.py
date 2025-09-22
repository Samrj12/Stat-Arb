"""
Quick start script for the Statistical Arbitrage backtester.
Runs a simplified demo to verify installation and basic functionality.
"""
import warnings
warnings.filterwarnings('ignore')

def quick_demo():
    """Run a quick 30-second demo to verify everything works."""
    print("🚀 Statistical Arbitrage Quick Start Demo")
    print("=" * 50)
    
    try:
        # 1. Generate synthetic data
        print("📊 Generating synthetic data...")
        from data.synthetic import generate_cointegrated_series
        data = generate_cointegrated_series(n=500, seed=42)
        print(f"   ✅ Generated {len(data)} data points")
        
        # 2. Compute signals
        print("🔍 Computing RLS signals...")
        from research.enhanced_signals import compute_enhanced_signals
        signals = compute_enhanced_signals(data, method="rls", adaptive_window=False)
        print(f"   ✅ Z-score range: {signals['z'].min():.2f} to {signals['z'].max():.2f}")
        
        # 3. Run basic backtest
        print("🎯 Running backtest...")
        from backtester.professional_backtest import ProfessionalBacktester, OrderSide
        
        backtester = ProfessionalBacktester(initial_capital=100000)
        current_position = 0
        trades_executed = 0
        
        for idx, row in signals.iterrows():
            timestamp = row['ts']
            x_price, y_price, z_score, beta = row['x'], row['y'], row['z'], row['beta']
            
            # Simple trading logic
            if current_position == 0 and abs(z_score) > 2.0:
                if z_score > 2.0:  # Short spread
                    backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                    backtester.execute_trade(timestamp, "X", OrderSide.BUY, beta, x_price)
                    current_position = -1
                else:  # Long spread
                    backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                    backtester.execute_trade(timestamp, "X", OrderSide.SELL, beta, x_price)
                    current_position = 1
                trades_executed += 1
                    
            elif current_position != 0 and abs(z_score) < 0.5:
                # Close position
                if current_position == 1:
                    backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                    backtester.execute_trade(timestamp, "X", OrderSide.BUY, beta, x_price)
                else:
                    backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                    backtester.execute_trade(timestamp, "X", OrderSide.SELL, beta, x_price)
                current_position = 0
                
            backtester.mark_to_market(timestamp, {"X": x_price, "Y": y_price})
        
        # 4. Get results
        metrics = backtester.get_performance_metrics()
        trade_summary = backtester.get_trade_summary()
        
        print(f"   ✅ Executed {trade_summary.get('total_trades', 0)} trades")
        
        # 5. Display results
        print("\n📈 RESULTS:")
        print(f"   Total Return:  {metrics.get('total_return_pct', 0):>8.2f}%")
        print(f"   Sharpe Ratio:  {metrics.get('sharpe_ratio', 0):>8.3f}")
        print(f"   Max Drawdown:  {metrics.get('max_drawdown_pct', 0):>8.2f}%")
        print(f"   Total Trades:  {trade_summary.get('total_trades', 0):>8}")
        
        # 6. Create basic visualization
        print("\n📊 Creating visualization...")
        import matplotlib.pyplot as plt
        import os
        
        os.makedirs('results', exist_ok=True)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Price series
        ax1.plot(signals['ts'], signals['x'], label='Asset X', alpha=0.8)
        ax1.plot(signals['ts'], signals['y'], label='Asset Y', alpha=0.8)
        ax1.set_title('Asset Price Series')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Z-score with entry/exit levels
        ax2.plot(signals['ts'], signals['z'], color='blue', linewidth=1)
        ax2.axhline(y=2.0, color='red', linestyle='--', alpha=0.7, label='Entry (+2σ)')
        ax2.axhline(y=-2.0, color='red', linestyle='--', alpha=0.7, label='Entry (-2σ)')
        ax2.axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Exit (+0.5σ)')
        ax2.axhline(y=-0.5, color='green', linestyle='--', alpha=0.7, label='Exit (-0.5σ)')
        ax2.set_title('Z-Score with Trading Signals')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Z-Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/quick_demo_chart.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Saved chart to: results/quick_demo_chart.png")
        
        print("\n🎉 QUICK DEMO SUCCESSFUL!")
        print("   The framework is working correctly.")
        print("   Run 'python run_full_demo.py' for the complete professional demo.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Quick demo failed: {str(e)}")
        print("   Please check that all requirements are installed:")
        print("   pip install -r requirements.txt")
        return False

if __name__ == "__main__":
    success = quick_demo()
    if not success:
        exit(1)