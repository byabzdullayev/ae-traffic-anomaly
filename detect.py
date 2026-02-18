import sys
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

# Sabit threshold (evaluate.py sonuçlarına göre ayarlandı)
THRESHOLD = 1.5

if len(sys.argv) != 2:
    print("Kullanım: python detect.py sample.csv")
    sys.exit(1)

file_path = sys.argv[1]

# Autoencoder mimarisi
class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

# Eğitim verisinden boyutu öğren
X_train = pd.read_csv("data/X_train.csv").values
input_dim = X_train.shape[1]

# Modeli yükle
model = Autoencoder(input_dim)
model.load_state_dict(torch.load("ae_model.pt"))
model.eval()

# Örnek veriyi yükle
sample = pd.read_csv(file_path).values
sample = torch.tensor(sample, dtype=torch.float32)

# Reconstruction error hesapla
with torch.no_grad():
    recon = model(sample)
    mse = ((sample - recon) ** 2).mean(dim=1).numpy()

score = mse.mean()

print(f"Anomaly score: {score:.6f}")

if score > THRESHOLD:
    print("Sonuç: ANOMALY")
else:
    print("Sonuç: NORMAL")

