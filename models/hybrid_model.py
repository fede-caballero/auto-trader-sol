import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class DualHybridLSTMTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4, 
                 num_lstm_layers: int = 1, num_transformer_layers: int = 2, 
                 dropout: float = 0.1):
        """
        Dual-Input Hybrid Architecture:
        - Macro Pathway (4h candles): LSTM + Transformer
        - Micro Pathway (15m candles): 1D CNN + MaxPool
        """
        super().__init__()
        
        # --- Macro Pathway (4h) ---
        self.macro_projection = nn.Linear(input_dim, d_model)
        self.lstm_macro = nn.LSTM(input_size=d_model, hidden_size=d_model, 
                                  num_layers=num_lstm_layers, batch_first=True, 
                                  dropout=dropout if num_lstm_layers > 1 else 0.0)
        
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, 
                                                    dim_feedforward=d_model*4, 
                                                    dropout=dropout, batch_first=True)
        self.transformer_macro = nn.TransformerEncoder(encoder_layers, num_layers=num_transformer_layers)
        
        # --- Micro Pathway (15m) ---
        # CNN1D expects [Batch, Channels, Length] so we will transpose the input
        self.cnn_micro = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=d_model, out_channels=d_model, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1) # Outputs [Batch, d_model, 1] allowing flexible sequence lengths
        )
        
        # --- Fusion & Output ---
        self.fc_out = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1) # Predict scalar (logit probability)
        )

    def forward(self, x_macro, x_micro):
        # x_macro shape: (batch_size, seq_len_4h, input_dim)
        # x_micro shape: (batch_size, seq_len_15m, input_dim)
        
        # 1. Macro Processing
        x_mac = self.macro_projection(x_macro)
        x_mac, _ = self.lstm_macro(x_mac)
        x_mac = self.pos_encoder(x_mac)
        x_mac = self.transformer_macro(x_mac)
        macro_emb = x_mac[:, -1, :] # Extract last sequence step context [B, d_model]
        
        # 2. Micro Processing
        # Transpose from [B, SEQ, F] to [B, F, SEQ] for Conv1D channel mapping
        x_mic = x_micro.transpose(1, 2)
        micro_out = self.cnn_micro(x_mic) # [B, d_model, 1]
        micro_emb = micro_out.squeeze(-1) # [B, d_model]
        
        # 3. Embedding Fusion
        combined = torch.cat((macro_emb, micro_emb), dim=1) # [B, d_model * 2]
        
        # 4. Final Output Prediction
        out = self.fc_out(combined)
        return out

if __name__ == "__main__":
    # Smoke test
    model = DualHybridLSTMTransformer(input_dim=7)
    dummy_macro = torch.randn(32, 26, 7) # batch_size, 26 candles of 4h, 7 features
    dummy_micro = torch.randn(32, 16, 7) # batch_size, 16 candles of 15m, 7 features
    output = model(dummy_macro, dummy_micro)
    print("Dual Model Output Shape:", output.shape) # Expected: (32, 1)

