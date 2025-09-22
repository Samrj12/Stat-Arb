# Data module for statistical arbitrage
from .synthetic import generate_cointegrated_series
from .market_data import MarketDataManager, get_demo_market_data

__all__ = ['generate_cointegrated_series', 'MarketDataManager', 'get_demo_market_data']