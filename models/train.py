import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
from hybrid_model import DualHybridLSTMTransformer

# --- Configuration ---
MAX_EXECUTION_TIME = 900  # 15m
EPOCHS = 100
BATCH_SIZE = 32
SEQ_LEN_MACRO = 36
SEQ_LEN_MICRO = 16        # 15m sequence length (exactly 4 macro hours)
LR = 0.00073
LOG_FILE = "results.log"

class DualTimeSeriesDataset(Dataset):
    def __init__(self, X_macro, X_micro, y):
        self.X_macro = torch.tensor(X_macro, dtype=torch.float32)
        self.X_micro = torch.tensor(X_micro, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_macro[idx], self.X_micro[idx], self.y[idx]

def load_and_align_datasets():
    path_4h = "data/processed/SOLUSDT_4h_processed.csv"
    path_15m = "data/processed/SOLUSDT_15m_processed.csv"
    
    if not os.path.exists(path_4h):
        path_4h = "../data/processed/SOLUSDT_4h_processed.csv"
        path_15m = "../data/processed/SOLUSDT_15m_processed.csv"
        
    df_4h = pd.read_csv(path_4h)
    df_15m = pd.read_csv(path_15m)
    
    df_4h['timestamp'] = pd.to_datetime(df_4h['timestamp'])
    df_15m['timestamp'] = pd.to_datetime(df_15m['timestamp'])
    
    features = ['log_return', 'open', 'high', 'low', 'close', 'volume', 'atr_approx_14']
    
    # Drop rows missing base features
    df_4h = df_4h.dropna(subset=features)
    df_15m = df_15m.dropna(subset=features)
    
    # Store true targets before normalization
    true_returns = df_4h['log_return'].values
    timestamps_4h = df_4h['timestamp'].values
    
    # Independent Standardization
    mean_4h = df_4h[features].mean()
    std_4h = df_4h[features].std()
    df_4h_norm = (df_4h[features] - mean_4h) / std_4h
    data_4h_np = df_4h_norm.values
    
    mean_15m = df_15m[features].mean()
    std_15m = df_15m[features].std()
    df_15m_norm = df_15m.copy()
    df_15m_norm[features] = (df_15m[features] - mean_15m) / std_15m
    
    X_macro, X_micro, y = [], [], []
    
    # Alignment: For each 4h sequence, find the 16 15m candles of the VERY LAST 4h block.
    for i in range(len(data_4h_np) - SEQ_LEN_MACRO):
        target_idx = i + SEQ_LEN_MACRO
        macro_seq = data_4h_np[i : target_idx]
        
        target_timestamp = pd.Timestamp(timestamps_4h[target_idx])
        
        # We need the 15m data preceding target_timestamp (which corresponds to the latest candle in macro_seq)
        mask = (df_15m['timestamp'] >= target_timestamp - pd.Timedelta(hours=4)) & \
               (df_15m['timestamp'] < target_timestamp)
               
        micro_slice = df_15m_norm[mask][features].values
        
        if len(micro_slice) == SEQ_LEN_MICRO:
            X_macro.append(macro_seq)
            X_micro.append(micro_slice)
            label = 1.0 if true_returns[target_idx] > 0 else 0.0
            y.append(label)
            
    return np.array(X_macro), np.array(X_micro), np.array(y), data_4h_np.shape[1]

def main():
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Data
    X_macro, X_micro, y, input_dim = load_and_align_datasets()
    
    split_idx = int(len(y) * 0.8)
    
    train_dataset = DualTimeSeriesDataset(X_macro[:split_idx], X_micro[:split_idx], y[:split_idx])
    val_dataset = DualTimeSeriesDataset(X_macro[split_idx:], X_micro[split_idx:], y[split_idx:])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Model Initialization
    model = DualHybridLSTMTransformer(input_dim=input_dim, d_model=64, nhead=4, 
                                      num_lstm_layers=1, num_transformer_layers=2).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # 4. Training Loop
    best_val_loss = float('inf')
    early_exit = False

    print(f"Starting training on {len(X_macro)} samples...")
    for epoch in range(EPOCHS):
        elapsed = time.time() - start_time
        if elapsed > MAX_EXECUTION_TIME:
            print(f"Time limit reached! ({elapsed:.2f}s). Exiting gracefully.")
            early_exit = True
            break
            
        model.train()
        train_loss = 0.0
        for b_mac, b_mic, b_y in train_loader:
            b_mac, b_mic, b_y = b_mac.to(device), b_mic.to(device), b_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(b_mac, b_mic).view(-1)
            loss = criterion(outputs, b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            
            if time.time() - start_time > MAX_EXECUTION_TIME:
                early_exit = True
                break

        if early_exit: break

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for b_mac, b_mic, b_y in val_loader:
                b_mac, b_mic, b_y = b_mac.to(device), b_mic.to(device), b_y.to(device)
                outputs = model(b_mac, b_mic).view(-1)
                loss = criterion(outputs, b_y)
                val_loss += loss.item()
                
        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), "best_model.pth")
            print(f"Saved new best model with Val Loss: {avg_val:.4f}")
            
        print(f"Epoch {epoch+1:03d} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f} | Elapsed: {time.time()-start_time:.1f}s")

    # 5. Reflection Logging
    val_bpb = best_val_loss
    with open(LOG_FILE, "a") as f:
        f.write(f"val_bpb: {val_bpb:.6f}\n")
        
    print(f"Training finalized. Logged val_bpb: {val_bpb:.6f}")

if __name__ == "__main__":
    main()
