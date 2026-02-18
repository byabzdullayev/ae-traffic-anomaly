import pandas as pd
from sklearn.preprocessing import StandardScaler

# NSL-KDD doğru kolon yapısı (41 özellik + label + difficulty)
cols = [f"f{i}" for i in range(41)] + ["label", "difficulty"]

train = pd.read_csv("data/KDDTrain+.txt", names=cols)
test = pd.read_csv("data/KDDTest+.txt", names=cols)

# Normal trafik seç
train_normal = train[train["label"] == "normal"]
print("Normal kayıt sayısı:", len(train_normal))

# Özellikleri ayır
X_train = train_normal.drop(["label", "difficulty"], axis=1)
X_test = test.drop(["label", "difficulty"], axis=1)
y_test = test["label"]

# Kategorik → sayısal
X_train = pd.get_dummies(X_train)
X_test = pd.get_dummies(X_test)

# Kolon hizalama
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# Ölçekleme
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Kaydet
pd.DataFrame(X_train).to_csv("data/X_train.csv", index=False)
pd.DataFrame(X_test).to_csv("data/X_test.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("Preprocessing tamamlandı.")

