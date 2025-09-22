"""
Real market data adapters for the Statistical Arbitrage backtester.
Supports Binance API and CSV file loading for BTC/ETH pairs.
"""
import numpy as np
import pandas as pd
import requests
import time
from typing import Optional, Dict, List, Tuple
import warnings
from datetime import datetime, timedelta

class BinanceDataAdapter:
    """
    Adapter for fetching real market data from Binance public API.
    Supports both REST API for historical data and basic rate limiting.
    """
    
    BASE_URL = "https://api.binance.com/api/v3"
    
    def __init__(self, rate_limit_delay: float = 0.1):
        """
        Initialize Binance adapter.
        
        Args:
            rate_limit_delay: Delay between API calls to respect rate limits
        """
        self.rate_limit_delay = rate_limit_delay
        
    def get_klines(self, symbol: str, interval: str, limit: int = 1000, 
                   start_time: Optional[int] = None, end_time: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch kline/candlestick data from Binance.
        
        Args:
            symbol: Trading pair (e.g., 'BTCUSDT', 'ETHUSDT')
            interval: Kline interval ('1m', '5m', '1h', etc.)
            limit: Number of klines to return (max 1000)
            start_time: Start time in milliseconds
            end_time: End time in milliseconds
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        url = f"{self.BASE_URL}/klines"
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        if start_time:
            params['startTime'] = start_time
        if end_time:
            params['endTime'] = end_time
            
        try:
            time.sleep(self.rate_limit_delay)  # Rate limiting
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Convert to DataFrame
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ])
            
            # Keep only relevant columns and convert types
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].copy()
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
            return df.sort_values('timestamp').reset_index(drop=True)
            
        except requests.RequestException as e:
            warnings.warn(f"Failed to fetch data for {symbol}: {e}")
            return pd.DataFrame()
            
    def get_pair_data(self, symbol_x: str, symbol_y: str, interval: str = '1m', 
                     limit: int = 1000, days_back: int = 7) -> Optional[pd.DataFrame]:
        """
        Fetch synchronized data for a trading pair (e.g., BTC/ETH).
        
        Args:
            symbol_x: First symbol (e.g., 'BTCUSDT')
            symbol_y: Second symbol (e.g., 'ETHUSDT')
            interval: Kline interval
            limit: Number of data points per symbol
            days_back: How many days back to fetch data
            
        Returns:
            DataFrame with columns: ts, x, y (closing prices)
        """
        # Calculate start time
        end_time = int(time.time() * 1000)
        start_time = end_time - (days_back * 24 * 60 * 60 * 1000)
        
        # Fetch data for both symbols
        print(f"Fetching {symbol_x} data...")
        df_x = self.get_klines(symbol_x, interval, limit, start_time, end_time)
        
        print(f"Fetching {symbol_y} data...")
        df_y = self.get_klines(symbol_y, interval, limit, start_time, end_time)
        
        if df_x.empty or df_y.empty:
            print(f"Failed to fetch data for {symbol_x} and/or {symbol_y}")
            return None
            
        # Merge on timestamp (inner join to ensure synchronization)
        df_x = df_x[['timestamp', 'close']].rename(columns={'close': 'x'})
        df_y = df_y[['timestamp', 'close']].rename(columns={'close': 'y'})
        
        df = pd.merge(df_x, df_y, on='timestamp', how='inner')
        df = df.rename(columns={'timestamp': 'ts'})
        
        print(f"Successfully fetched {len(df)} synchronized data points")
        return df.sort_values('ts').reset_index(drop=True)


class CSVDataLoader:
    """
    Loader for CSV files containing historical price data.
    Supports various CSV formats and automatic column detection.
    """
    
    @staticmethod
    def load_pair_csv(file_path: str, timestamp_col: str = 'timestamp', 
                     x_col: str = 'x', y_col: str = 'y') -> Optional[pd.DataFrame]:
        """
        Load pair data from CSV file.
        
        Args:
            file_path: Path to CSV file
            timestamp_col: Name of timestamp column
            x_col: Name of X price column
            y_col: Name of Y price column
            
        Returns:
            DataFrame with columns: ts, x, y
        """
        try:
            df = pd.read_csv(file_path)
            
            # Check if required columns exist
            if not all(col in df.columns for col in [timestamp_col, x_col, y_col]):
                print(f"Required columns not found. Available columns: {list(df.columns)}")
                return None
                
            # Select and rename columns
            df = df[[timestamp_col, x_col, y_col]].copy()
            df = df.rename(columns={timestamp_col: 'ts', x_col: 'x', y_col: 'y'})
            
            # Convert timestamp
            df['ts'] = pd.to_datetime(df['ts'])
            
            # Convert prices to numeric
            df['x'] = pd.to_numeric(df['x'], errors='coerce')
            df['y'] = pd.to_numeric(df['y'], errors='coerce')
            
            # Remove any rows with NaN values
            df = df.dropna().reset_index(drop=True)
            
            print(f"Loaded {len(df)} data points from CSV")
            return df.sort_values('ts').reset_index(drop=True)
            
        except Exception as e:
            print(f"Failed to load CSV file {file_path}: {e}")
            return None
    
    @staticmethod
    def save_pair_csv(df: pd.DataFrame, file_path: str):
        """Save pair data to CSV file."""
        try:
            df.to_csv(file_path, index=False)
            print(f"Saved data to {file_path}")
        except Exception as e:
            print(f"Failed to save CSV file {file_path}: {e}")


class MarketDataManager:
    """
    High-level manager for market data operations.
    Handles caching, data validation, and format standardization.
    """
    
    def __init__(self, cache_dir: str = "data/cache"):
        """
        Initialize market data manager.
        
        Args:
            cache_dir: Directory for caching downloaded data
        """
        self.cache_dir = cache_dir
        self.binance = BinanceDataAdapter()
        self.csv_loader = CSVDataLoader()
        
        # Setup cache directory
        import os
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_crypto_pair(self, pair: str = "BTC_ETH", interval: str = "1m", 
                       limit: int = 1000, use_cache: bool = True, 
                       days_back: int = 7) -> Optional[pd.DataFrame]:
        """
        Get cryptocurrency pair data with caching.
        
        Args:
            pair: Pair identifier ("BTC_ETH", "BTC_LTC", etc.)
            interval: Data interval
            limit: Number of data points
            use_cache: Whether to use cached data
            days_back: Days of historical data
            
        Returns:
            DataFrame with columns: ts, x, y
        """
        # Define symbol mappings
        pair_map = {
            "BTC_ETH": ("BTCUSDT", "ETHUSDT"),
            "BTC_LTC": ("BTCUSDT", "LTCUSDT"),
            "ETH_LTC": ("ETHUSDT", "LTCUSDT"),
            "BTC_ADA": ("BTCUSDT", "ADAUSDT"),
            "ETH_ADA": ("ETHUSDT", "ADAUSDT")
        }
        
        if pair not in pair_map:
            print(f"Unsupported pair: {pair}. Available: {list(pair_map.keys())}")
            return None
            
        symbol_x, symbol_y = pair_map[pair]
        cache_file = f"{self.cache_dir}/{pair}_{interval}_{days_back}d.csv"
        
        # Try to load from cache first
        if use_cache:
            import os
            if os.path.exists(cache_file):
                # Check if cache is recent (less than 1 hour old)
                cache_age = time.time() - os.path.getmtime(cache_file)
                if cache_age < 3600:  # 1 hour
                    print(f"Loading from cache: {cache_file}")
                    return self.csv_loader.load_pair_csv(cache_file)
                    
        # Fetch fresh data
        print(f"Fetching fresh data for {pair}...")
        df = self.binance.get_pair_data(symbol_x, symbol_y, interval, limit, days_back)
        
        if df is not None and len(df) > 0:
            # Save to cache
            self.csv_loader.save_pair_csv(df, cache_file)
            return self.validate_and_clean_data(df)
            
        return None
        
    def validate_and_clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate and clean market data.
        
        Args:
            df: Raw market data DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove any duplicate timestamps
        df = df.drop_duplicates(subset=['ts']).reset_index(drop=True)
        
        # Remove extreme outliers (beyond 5 standard deviations)
        for col in ['x', 'y']:
            mean_val = df[col].mean()
            std_val = df[col].std()
            outlier_mask = np.abs(df[col] - mean_val) > 5 * std_val
            if outlier_mask.any():
                print(f"Removed {outlier_mask.sum()} outliers from column {col}")
                df = df[~outlier_mask].reset_index(drop=True)
                
        # Ensure positive prices
        df = df[(df['x'] > 0) & (df['y'] > 0)].reset_index(drop=True)
        
        # Check for minimum data points
        if len(df) < 100:
            warnings.warn(f"Warning: Only {len(df)} data points available")
            
        return df
    
    def get_sample_data(self) -> Dict[str, pd.DataFrame]:
        """
        Get sample datasets for testing and demonstration.
        
        Returns:
            Dictionary of sample datasets
        """
        datasets = {}
        
        # Try to get BTC/ETH data
        try:
            btc_eth = self.get_crypto_pair("BTC_ETH", interval="5m", days_back=3)
            if btc_eth is not None and len(btc_eth) > 50:
                datasets["BTC_ETH"] = btc_eth
        except Exception as e:
            print(f"Could not fetch BTC/ETH: {e}")
            
        return datasets


# Convenience function for quick data access
def get_demo_market_data(pair: str = "BTC_ETH") -> Optional[pd.DataFrame]:
    """
    Quick function to get market data for demo purposes.
    
    Args:
        pair: Cryptocurrency pair to fetch
        
    Returns:
        DataFrame with market data or None if failed
    """
    manager = MarketDataManager()
    return manager.get_crypto_pair(pair, interval="5m", days_back=2)


if __name__ == "__main__":
    print("=== Market Data Adapter ===")
    
    manager = MarketDataManager()
    df = manager.get_crypto_pair("BTC_ETH", interval="5m", days_back=2)
    
    if df is not None:
        print(f"\nFetched {len(df)} data points for BTC/ETH")
        print(f"Time range: {df['ts'].min()} to {df['ts'].max()}")
        print(f"BTC price range: ${df['x'].min():.0f} - ${df['x'].max():.0f}")
        print(f"ETH price range: ${df['y'].min():.0f} - ${df['y'].max():.0f}")
        
        from scipy.stats import pearsonr
        correlation = pearsonr(df['x'], df['y'])[0]
        print(f"BTC-ETH correlation: {correlation:.3f}")
        
    else:
        print("Failed to fetch market data")