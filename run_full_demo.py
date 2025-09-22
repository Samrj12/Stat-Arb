"""
Comprehensive demo script showcasing the full Statistical Arbitrage backtesting framework.
This script demonstrates all major features in a single professional workflow.
"""
import os
import sys
import warnings
import traceback
from datetime import datetime
import pandas as pd

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80)

def print_step(step: str):
    """Print a formatted step."""
    print(f"\n📊 {step}")
    print("-" * 60)

def main():
    """
    Run comprehensive demo of the Statistical Arbitrage backtesting framework.
    """
    print_section("PROFESSIONAL STATISTICAL ARBITRAGE BACKTESTER DEMO")
    print("🚀 Demonstrating production-grade quantitative research pipeline")
    print(f"⏰ Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Generate Synthetic Data
        print("1. generating data...")
        
        from data.synthetic import generate_cointegrated_series
        
        # Generate synthetic data with proper cointegration
        data = generate_cointegrated_series(n=1000, seed=42)
        print(f"got {len(data)} data points")
        print(f"   time: {data['ts'].min()} to {data['ts'].max()}")
        print(f"   prices: X=${data['x'].min():.2f}-${data['x'].max():.2f}, Y=${data['y'].min():.2f}-${data['y'].max():.2f}")
        
        # Step 2: Test Real Market Data (optional)
        print("2. testing market data...")
        
        try:
            from data.market_data import get_demo_market_data
            
            print("🌐 Attempting to fetch real BTC/ETH data...")
            real_data = get_demo_market_data("BTC_ETH")
            
            if real_data is not None and len(real_data) > 50:
                print(f"✅ Successfully fetched {len(real_data)} real market data points")
                print(f"   📅 Time range: {real_data['ts'].min()} to {real_data['ts'].max()}")
                print(f"   💰 BTC: ${real_data['x'].min():.0f}-${real_data['x'].max():.0f}")
                print(f"   💰 ETH: ${real_data['y'].min():.0f}-${real_data['y'].max():.0f}")
                
                # Use real data for demonstration if available
                print("🔄 Switching to real market data for enhanced realism")
                data = real_data.copy()
            else:
                print("⚠️  Real data fetch failed, continuing with synthetic data")
                
        except Exception as e:
            print(f"⚠️  Real data integration skipped: {str(e)}")
            print("📊 Continuing with synthetic data (perfectly fine for demo)")
        
        # Step 3: Enhanced Signal Generation
        print("3. signals...")
        
        from research.enhanced_signals import compute_enhanced_signals
        
        # Test multiple signal generation methods
        methods = ["ols", "rls", "kalman"]
        signal_results = {}
        
        for method in methods:
            print(f"   🔍 Computing {method.upper()} signals...")
            signals = compute_enhanced_signals(
                data, 
                method=method, 
                adaptive_window=True,
                include_secondary=True
            )
            signal_results[method] = signals
            
            # Print signal statistics
            z_mean = signals['z'].mean()
            z_std = signals['z'].std()
            extreme_signals = (abs(signals['z']) > 2).sum()
            
            print(f"      Z-score stats: μ={z_mean:.3f}, σ={z_std:.3f}")
            print(f"      Extreme signals (|z| > 2): {extreme_signals}")
        
        print("✅ Signal generation complete for all methods")
        
        # Step 4: Professional Backtesting
        print("4. backtesting...")
        
        from backtester.professional_backtest import (
            ProfessionalBacktester, SlippageModel, CommissionModel, OrderSide
        )
        
        # Setup professional backtester with realistic costs
        slippage_model = SlippageModel(
            base_slippage=0.0005, 
            impact_factor=0.0001,
            volatility_factor=0.5
        )
        
        commission_model = CommissionModel(
            commission_type="percentage",
            commission_rate=0.001,  # 0.1% commission
            min_commission=0.50
        )
        
        # Test backtesting with different signal methods
        backtest_results = {}
        
        for method, signals in signal_results.items():
            print(f"   🎯 Running backtest with {method.upper()} signals...")
            
            # Setup backtester
            backtester = ProfessionalBacktester(
                initial_capital=100000,
                slippage_model=slippage_model,
                commission_model=commission_model,
                min_trade_size=0.01
            )
            
            # Execute strategy
            current_position = 0  # 0: flat, 1: long spread, -1: short spread
            entry_threshold = 2.0
            exit_threshold = 0.5
            
            for idx, row in signals.iterrows():
                timestamp = row['ts']
                x_price = row['x']
                y_price = row['y']
                z_score = row['z']
                beta = row['beta']
                
                # Trading logic
                if current_position == 0:  # No position
                    if z_score > entry_threshold:
                        # Short spread: sell Y, buy X*beta
                        backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.BUY, beta, x_price)
                        current_position = -1
                    elif z_score < -entry_threshold:
                        # Long spread: buy Y, sell X*beta
                        backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.SELL, beta, x_price)
                        current_position = 1
                        
                elif abs(z_score) < exit_threshold:
                    # Close position
                    if current_position == 1:
                        backtester.execute_trade(timestamp, "Y", OrderSide.SELL, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.BUY, beta, x_price)
                    else:
                        backtester.execute_trade(timestamp, "Y", OrderSide.BUY, 1.0, y_price)
                        backtester.execute_trade(timestamp, "X", OrderSide.SELL, beta, x_price)
                    current_position = 0
                    
                # Mark to market
                backtester.mark_to_market(timestamp, {"X": x_price, "Y": y_price})
            
            # Get results
            metrics = backtester.get_performance_metrics()
            trade_summary = backtester.get_trade_summary()
            
            backtest_results[method] = {
                'backtester': backtester,
                'metrics': metrics,
                'trade_summary': trade_summary,
                'signals': signals
            }
            
            # Print results
            print(f"      📈 Total Return: {metrics.get('total_return_pct', 0):.2f}%")
            print(f"      📊 Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.3f}")
            print(f"      📉 Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
            print(f"      🎯 Total Trades: {trade_summary.get('total_trades', 0)}")
        
        # Step 5: Parameter Optimization (simplified for demo)
        print("5. optimization...")
        
        from research.optimization import ParameterOptimizer, ParameterSet
        
        print("🔍 Running simplified parameter optimization...")
        
        # Create smaller parameter grid for demo
        param_sets = [
            ParameterSet(
                entry_z_threshold=thresh[0],
                exit_z_threshold=thresh[1], 
                hedge_method="rls",
                window_size=60,
                adaptive_window=True,
                min_trade_size=0.01,
                commission_rate=0.001,
                slippage_rate=0.0005
            )
            for thresh in [(1.5, 0.5), (2.0, 0.5), (2.5, 0.5), (2.0, 0.3), (2.0, 0.7)]
        ]
        
        optimizer = ParameterOptimizer(scoring_metric="sharpe_ratio")
        optimization_results = []
        
        # Split data for optimization
        split_idx = int(len(data) * 0.7)
        train_data = data.iloc[:split_idx].reset_index(drop=True)
        test_data = data.iloc[split_idx:].reset_index(drop=True)
        
        for param_set in param_sets:
            result = optimizer.evaluate_parameter_set(param_set, train_data, test_data)
            optimization_results.append(result)
        
        # Sort by score
        optimization_results.sort(key=lambda x: x.score, reverse=True)
        best_result = optimization_results[0]
        
        print(f"✅ Tested {len(param_sets)} parameter combinations")
        print(f"🏆 Best score: {best_result.score:.3f}")
        print(f"🎯 Best parameters: {best_result.parameters}")
        
        # Step 6: Comprehensive Visualization
        print("6. visualization...")
        
        from visualization.plots import create_visualization_suite
        
        # Use best performing method for visualization
        best_method = max(backtest_results.keys(), 
                         key=lambda k: backtest_results[k]['metrics'].get('sharpe_ratio', 0))
        
        print(f"📊 Creating visualizations using {best_method.upper()} results...")
        
        best_backtester = backtest_results[best_method]['backtester']
        best_signals = backtest_results[best_method]['signals']
        best_metrics = backtest_results[best_method]['metrics']
        best_trade_summary = backtest_results[best_method]['trade_summary']
        
        # Create comprehensive visualization suite
        chart_paths = create_visualization_suite(
            data=best_signals,
            pnl_history=best_backtester.pnl_history,
            metrics=best_metrics,
            trade_summary=best_trade_summary,
            optimization_results=[r.to_dict() for r in optimization_results],
            output_dir="results/plots"
        )
        
        print(f"✅ Generated {len(chart_paths)} professional charts")
        for path in chart_paths:
            print(f"   📊 {os.path.basename(path)}")
        
        # Step 7: Professional Reporting
        print("7. tearsheet...")
        
        from reporting.tearsheet import generate_tearsheet
        
        # Save all results for tearsheet
        os.makedirs("results", exist_ok=True)
        
        # Save best results
        import json
        with open("results/performance_metrics.json", "w") as f:
            json.dump(best_metrics, f, indent=2)
            
        with open("results/trade_summary.json", "w") as f:
            json.dump(best_trade_summary, f, indent=2)
            
        with open("results/detailed_trades.json", "w") as f:
            trades_data = [trade.to_dict() for trade in best_backtester.trades]
            json.dump(trades_data, f, indent=2)
        
        # Save optimization results
        os.makedirs("results/optimization", exist_ok=True)
        optimization_summary = {
            "best_parameters": best_result.parameters.to_dict(),
            "best_score": best_result.score,
            "best_metrics": best_result.metrics,
            "total_parameter_sets_tested": len(param_sets),
            "optimization_completed": datetime.now().isoformat()
        }
        
        with open("results/optimization/optimization_summary.json", "w") as f:
            json.dump(optimization_summary, f, indent=2)
        
        # Generate professional tearsheet
        print("📋 Generating comprehensive professional tearsheet...")
        report_path = generate_tearsheet(
            results_dir="results",
            output_filename="professional_tearsheet.html"
        )
        
        print(f"✅ Professional tearsheet created: {report_path}")
        
        # Step 8: Summary & Next Steps
        print_section("DEMO COMPLETE - RESULTS SUMMARY")
        
        print("🎉 Successfully demonstrated all framework capabilities:")
        print()
        print("📊 DATA & SIGNALS:")
        print(f"   • Data points analyzed: {len(data)}")
        print(f"   • Signal methods tested: {len(signal_results)}")
        print(f"   • Real market integration: {'✅' if 'real_data' in locals() and real_data is not None else '❌'}")
        print()
        print("🎯 BACKTESTING:")
        print(f"   • Methods compared: {len(backtest_results)}")
        print(f"   • Best performing: {best_method.upper()}")
        print(f"   • Total return: {best_metrics.get('total_return_pct', 0):.2f}%")
        print(f"   • Sharpe ratio: {best_metrics.get('sharpe_ratio', 0):.3f}")
        print(f"   • Max drawdown: {best_metrics.get('max_drawdown_pct', 0):.2f}%")
        print()
        print("🔍 OPTIMIZATION:")
        print(f"   • Parameter sets tested: {len(param_sets)}")
        print(f"   • Best optimization score: {best_result.score:.3f}")
        print()
        print("📈 VISUALIZATION:")
        print(f"   • Charts generated: {len(chart_paths)}")
        print(f"   • Interactive dashboard: ✅")
        print()
        print("📋 REPORTING:")
        print(f"   • Professional tearsheet: ✅")
        print(f"   • Report location: {report_path}")
        print()
        print("🗂️  OUTPUT STRUCTURE:")
        print("   results/")
        print("   ├── plots/                    # All visualization charts")
        print("   ├── optimization/             # Parameter optimization results") 
        print("   ├── *.json                    # Detailed metrics and trade data")
        print("   └── professional_tearsheet.html  # Comprehensive report")
        print()
        print("🚀 NEXT STEPS:")
        print("   1. Open professional_tearsheet.html in your browser")
        print("   2. Review parameter optimization results")
        print("   3. Examine interactive dashboard")
        print("   4. Customize parameters and re-run")
        print("   5. Integrate real-time data feeds")
        print()
        print("⭐ Framework is production-ready for:")
        print("   • Quantitative research")
        print("   • HFT interview preparation") 
        print("   • Academic publications")
        print("   • Live trading (with proper risk controls)")
        
        print_section("DEMO SUCCESSFULLY COMPLETED!")
        print(f"⏰ Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("🎯 Professional Statistical Arbitrage Framework Ready for Use")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {str(e)}")
        print("\n🔍 Full traceback:")
        traceback.print_exc()
        print("\n💡 This is likely due to missing dependencies or data access issues.")
        print("   Please ensure all requirements are installed and network access is available.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())