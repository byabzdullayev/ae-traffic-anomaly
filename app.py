from flask import Flask, render_template, request, jsonify
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import random

app = Flask(__name__)

# ---------------- AYARLAR ---------------- #

THRESHOLD = 1.5
attack_count = 0
score_history = []
model = None

# ---------------- MODEL ---------------- #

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


# --- Modeli güvenli yükle ---
try:
    X_train = pd.read_csv("data/X_train.csv").values
    input_dim = X_train.shape[1]

    model = Autoencoder(input_dim)
    model.load_state_dict(torch.load("ae_model.pt"))
    model.eval()

    print("✔ Model yüklendi")

except Exception as e:
    print("⚠ Model yüklenemedi:", e)
    model = None


# ---------------- ANALYZE ---------------- #

def analyze(df):
    global attack_count, score_history, model

    if model is None:
        # Dummy mod
        score = float(df.sum().sum()) % 5
        result = "ANOMALY" if score > 2.5 else "NORMAL"

    else:
        sample = torch.tensor(df.values, dtype=torch.float32)

        # Boyut kontrolü → RuntimeError önler
        if sample.shape[1] != model.encoder[0].in_features:
            return "DIMENSION_ERROR", 0

        with torch.no_grad():
            recon = model(sample)
            mse = ((sample - recon) ** 2).mean(dim=1).numpy()

        score = float(mse.mean())
        result = "ANOMALY" if score > THRESHOLD else "NORMAL"

    if result == "ANOMALY":
        attack_count += 1

    # zaman serisi
    score_history.append(score)
    if len(score_history) > 20:
        score_history.pop(0)

    return result, score


# ---------------- DASHBOARD ---------------- #

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    score = None

    if request.method == "POST":

        if "demo" in request.form:
            # gerçek veri kullan
            df = pd.read_csv("data/X_test.csv").head(1)

        elif "simulate" in request.form:
            df = pd.read_csv("data/X_test.csv").sample(1)

            # rastgele saldırı simülasyonu
            if random.random() < 0.5:
                df.iloc[0] = df.iloc[0] * random.uniform(5, 20)

        else:
            file = request.files["file"]
            try:
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                df = pd.read_csv(file, encoding="latin1")

        result, score = analyze(df)

    return render_template(
        "index.html",
        result=result,
        score=score,
        threshold=THRESHOLD,
        attack_count=attack_count,
        history=score_history
    )


# ---------------- REST API ---------------- #

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data or "values" not in data:
            return jsonify({"error": "No data provided"}), 400

        df = pd.DataFrame(data["values"])
        result, score = analyze(df)

        return jsonify({
            "result": result,
            "score": score,
            "threshold": THRESHOLD
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
@app.route("/stream")
def stream():
    try:
        df = pd.read_csv("data/X_test.csv").sample(1)

        if random.random() < 0.4:
            df.iloc[0] = df.iloc[0] * random.uniform(5, 20)

        result, score = analyze(df)

        return jsonify({
            "result": result,
            "score": score,
            "attack_count": attack_count,
            "history": score_history
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------- RUN ---------------- #

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)

