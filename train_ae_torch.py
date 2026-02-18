import torch
import torch.nn as nn
import pandas as pd

# Veri yükle
X_train = pd.read_csv("data/X_train.csv").values
X_test = pd.read_csv("data/X_test.csv").values
y_test = pd.read_csv("data/y_test.csv").values.ravel()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

# Model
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
        z = self.encoder(x)
        return self.decoder(z)

model = Autoencoder(X_train.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Eğitim
for epoch in range(10):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, X_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# Anomali skoru
with torch.no_grad():
    recon = model(X_test)
    mse = ((X_test - recon) ** 2).mean(dim=1)

threshold = torch.quantile(mse, 0.95)
pred = (mse > threshold).int()

true = (y_test != "normal").astype(int)
accuracy = (pred.numpy() == true).mean()

print("Threshold:", threshold.item())
print("Accuracy:", accuracy)

# Modeli kaydet
torch.save(model.state_dict(), "ae_model.pt")
print("Model kaydedildi: ae_model.pt")

