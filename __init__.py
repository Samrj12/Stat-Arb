"""
Professional Statistical Arbitrage Backtesting Framework

A production-grade statistical arbitrage backtesting system with:
- Advanced signal generation (OLS, RLS, Kalman filtering)
- Professional event-driven backtester with realistic costs
- Comprehensive parameter optimization and robustness testing
- Automated visualization and professional reporting
- Real market data integration (Binance API + CSV)
"""

__version__ = "1.0.0"
__author__ = "Quantitative Research Team"
__email__ = "research@example.com"

# Core imports for easy access
from data.synthetic import generate_cointegrated_series
from research.enhanced_signals import compute_enhanced_signals
from backtester.professional_backtest import ProfessionalBacktester
from visualization.plots import create_visualization_suite
from reporting.tearsheet import generate_tearsheet

__all__ = [
    'generate_cointegrated_series',
    'compute_enhanced_signals', 
    'ProfessionalBacktester',
    'create_visualization_suite',
    'generate_tearsheet'
]