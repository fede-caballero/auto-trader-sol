import os
import sys
import torch
import pandas as pd
import numpy as np

from core.prepare import DataPreparer
from models.hybrid_model import DualHybridLSTMTransformer

# When we import train.py, it expects hybrid_model to be in the same path
sys.path.append(os.path.join(os.path.dirname(__file__), "models"))
from models.train import SEQ_LEN_MACRO, SEQ_LEN_MICRO

def get_normalization_params():
    """
    Recalculates the exact mean and std used during training for both datasets.
    """
    path_4h = "data/processed/SOLUSDT_4h_processed.csv"
    path_15m = "data/processed/SOLUSDT_15m_processed.csv"
    
    if not os.path.exists(path_4h) or not os.path.exists(path_15m):
        raise FileNotFoundError(f"Missing processed datasets in data/processed/")
        
    df_4h = pd.read_csv(path_4h)
    df_15m = pd.read_csv(path_15m)
    
    features = ['log_return', 'open', 'high', 'low', 'close', 'volume', 'atr_approx_14']
    
    mean_4h = df_4h[features].mean().values
    std_4h = df_4h[features].std().values
    
    mean_15m = df_15m[features].mean().values
    std_15m = df_15m[features].std().values
    
    return mean_4h, std_4h, mean_15m, std_15m

def get_signal():
    """
    Core inference function for Dual-Input Architecture.
    """
    mean_4h, std_4h, mean_15m, std_15m = get_normalization_params()
    
    preparer = DataPreparer()
    preparer.raw_dir = "data/raw"
    preparer.processed_dir = "data/processed"
    
    # Live data files
    raw_4h_file = "data/raw/SOLUSDT_4h_live_raw.csv"
    raw_15m_file = "data/raw/SOLUSDT_15m_live_raw.csv"
    
    # 1. Fetch & Process 4h
    out_raw_4h = preparer.download_binance_klines("SOLUSDT", "4h", limit=200)
    if out_raw_4h and os.path.exists(out_raw_4h):
        os.rename(out_raw_4h, raw_4h_file)
    out_proc_4h = preparer.create_features(raw_4h_file)
    df_live_4h = pd.read_csv(out_proc_4h)
    
    # 2. Fetch & Process 15m
    out_raw_15m = preparer.download_binance_klines("SOLUSDT", "15m", limit=3200)
    if out_raw_15m and os.path.exists(out_raw_15m):
        os.rename(out_raw_15m, raw_15m_file)
    out_proc_15m = preparer.create_features(raw_15m_file)
    df_live_15m = pd.read_csv(out_proc_15m)
    
    if len(df_live_4h) < SEQ_LEN_MACRO or len(df_live_15m) < SEQ_LEN_MICRO:
        raise ValueError("Not enough live data fetched!")
    
    features = ['log_return', 'open', 'high', 'low', 'close', 'volume', 'atr_approx_14']
    
    # 3. Extract latest sequences
    latest_4h = df_live_4h[features].tail(SEQ_LEN_MACRO).values
    latest_15m = df_live_15m[features].tail(SEQ_LEN_MICRO).values
    
    # 4. Standardize individually based on training distribution
    norm_4h = (latest_4h - mean_4h) / (std_4h + 1e-8)
    norm_15m = (latest_15m - mean_15m) / (std_15m + 1e-8)
    
    t_mac = torch.tensor(norm_4h, dtype=torch.float32).unsqueeze(0)
    t_mic = torch.tensor(norm_15m, dtype=torch.float32).unsqueeze(0)
    
    # 5. Load dual model
    model_path = "models/champion_model.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Make sure to download {model_path} first!")
    
    model = DualHybridLSTMTransformer(
        input_dim=len(features), 
        d_model=64, 
        nhead=4, 
        num_lstm_layers=1,
        num_transformer_layers=2
    )
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=True))
    model.eval()
    
    # 6. Inference
    with torch.no_grad():
        raw_logit = model(t_mac, t_mic).squeeze().item()
    
    # Convert logit to probability of log_return > 0
    probability_up = torch.sigmoid(torch.tensor(raw_logit)).item()
    current_price = df_live_4h['close'].iloc[-1]
    
    if probability_up > 0.5:
        signal = "LONG"
        confidence = probability_up * 100
    else:
        signal = "SHORT"
        confidence = (1 - probability_up) * 100
    
    return {
        "signal": signal,
        "confidence": confidence,
        "probability_up": probability_up,
        "price": current_price,
        "raw_logit": raw_logit,
    }

def predict_latest_market():
    print("=== SOL/USDT Dual-Input Auto-Trader ===")
    print(f"Loading champion model with Macro={SEQ_LEN_MACRO}, Micro={SEQ_LEN_MICRO}")
    
    print("1. Extracting historical mean & std for normalization...")
    print("2. Fetching current LIVE market data from Binance...")
    
    result = get_signal()
    
    print("3. Normalizing live sequence cross-correlated sets...")
    print("4. Loading neural network weights...")
    
    print("\n--- INFERENCE RESULTS ---")
    print(f"Current SOL/USDT Price  : ${result['price']:,.4f}")
    if result['signal'] == "LONG":
        print(f"Network Signal          : 🟢 LONG (BULLISH)")
    else:
        print(f"Network Signal          : 🔴 SHORT (BEARISH)")
    print(f"Confidence Level        : {result['confidence']:.2f}%")
    print("=================================")

if __name__ == "__main__":
    predict_latest_market()

