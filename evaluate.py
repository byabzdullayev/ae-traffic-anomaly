import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix

# Veri yükle
X_train = pd.read_csv("data/X_train.csv").values
X_test = pd.read_csv("data/X_test.csv").values
y_test = pd.read_csv("data/y_test.csv").values.ravel()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# Model tanımı (train_ae_torch.py ile aynı)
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

# Modeli eğit (kısa eğitim)
model = Autoencoder(X_train.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, X_train)
    loss.backward()
    optimizer.step()

# Reconstruction error
with torch.no_grad():
    recon = model(X_test)
    mse = ((X_test - recon) ** 2).mean(dim=1).numpy()

# Gerçek etiketler (normal=0, attack=1)
y_true = (y_test != "normal").astype(int)

# Threshold
import numpy as np
threshold = np.percentile(mse, 60)
y_pred = (mse > threshold).astype(int)

# Metrikler
roc = roc_auc_score(y_true, mse)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print("\n=== Model Performance ===")
print(f"ROC-AUC:   {roc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)

