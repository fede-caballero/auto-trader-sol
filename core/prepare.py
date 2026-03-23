import os
import requests
import pandas as pd
import logging
from datetime import datetime
from typing import Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

class DataPreparer:
    def __init__(self, data_dir: str = "data"):
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def download_binance_klines(self, symbol: str, interval: str, limit: int = 1000) -> Optional[str]:
        """
        Downloads OHLCV data from Binance Public API, with pagination support for limits > 1000.
        """
        urls = [
            "https://data-api.binance.vision/api/v3/klines",
            "https://api.binance.com/api/v3/klines",
        ]
        
        logger.info(f"Downloading {limit} klines for {symbol} at {interval} interval...")
        all_data = []
        end_time = None
        remaining = limit
        
        while remaining > 0:
            batch_limit = min(1000, remaining)
            params = {
                "symbol": symbol,
                "interval": interval,
                "limit": batch_limit
            }
            if end_time:
                params["endTime"] = end_time
                
            response = None
            for url in urls:
                try:
                    response = requests.get(url, params=params, timeout=10)
                    response.raise_for_status()
                    break
                except requests.exceptions.RequestException:
                    continue
            
            if response is None or response.status_code != 200:
                logger.error(f"API failed for {symbol} at batch {len(all_data)}")
                break
                
            data = response.json()
            if not data:
                break
                
            all_data = data + all_data
            remaining -= len(data)
            end_time = data[0][0] - 1  # Timestamp of the earliest candle minus 1ms
            
        if not all_data:
            return None
            
        try:
            columns = [
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
            ]
            df = pd.DataFrame(all_data, columns=columns)
            
            # Sort and drop duplicates in case of overlap
            df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            # Enforce the strict limit from the tail
            df = df.tail(limit)
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            numeric_cols = ['open', 'high', 'low', 'close', 'volume']
            df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            
            output_file = os.path.join(self.raw_dir, f"{symbol}_{interval}_raw.csv")
            df.to_csv(output_file, index=False)
            logger.info(f"Raw data saved to {output_file}")
            
            return output_file
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error downloading data: {e}")
            return None

    def create_features(self, raw_file_path: str) -> Optional[str]:
        """
        Processes raw data, creates minimal baseline features (OHLCV+ATR), and formats for dual-input loading.
        """
        if not os.path.exists(raw_file_path):
            logger.error(f"Raw file {raw_file_path} not found.")
            return None
            
        try:
            df = pd.read_csv(raw_file_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            import numpy as np
            df['log_return'] = np.log(df['close'] / df['close'].shift(1))
            
            df['tr1'] = df['high'] - df['low']
            df['tr2'] = abs(df['high'] - df['close'].shift(1))
            df['tr3'] = abs(df['low'] - df['close'].shift(1))
            df['true_range'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
            df['atr_approx_14'] = df['true_range'].rolling(window=14).mean()
            df = df.drop(columns=['tr1', 'tr2', 'tr3', 'true_range'])
            
            df = df.dropna()
            
            base_name = os.path.basename(raw_file_path).replace("_raw.csv", "")
            output_file = os.path.join(self.processed_dir, f"{base_name}_processed.csv")
            
            df.to_csv(output_file, index=False)
            logger.info(f"Processed MTF features saved to {output_file}")
            
            return output_file
            
        except Exception as e:
            logger.error(f"Error processing features: {e}")
            return None

if __name__ == "__main__":
    preparer = DataPreparer()
    symbol = "SOLUSDT"
    
    # 1. Download 4h data
    raw_4h = preparer.download_binance_klines(symbol, "4h", limit=1000)
    
    # 2. Download 15m data (need 16x more to cover the same 1000 4h periods = 16000)
    # Capping at 8000 (2000 hours = 83 days) to save time/bandwidth,
    # the merge uses bfill to handle the missing tail.
    raw_15m = preparer.download_binance_klines(symbol, "15m", limit=8000)
    
    if raw_4h:
        processed_4h = preparer.create_features(raw_4h)
    
    if raw_15m:
        processed_15m = preparer.create_features(raw_15m)
        
    if raw_4h and raw_15m:
        logger.info("Dual-Input MTF Data preparation complete. Ready for remote sync.")
