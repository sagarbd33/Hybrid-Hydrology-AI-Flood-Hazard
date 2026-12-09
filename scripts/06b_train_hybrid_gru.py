# -*- coding: utf-8 -*-

#%% Paths and settings
import pickle
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from keras.callbacks import EarlyStopping
from keras.layers import GRU, Dense, Dropout, Input
from keras.models import Sequential
from keras.optimizers import Nadam
from keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

GRU_DIR   = BASE / "GRU" / "HEC-HMS-GRU"
DATA_FILE = GRU_DIR / "GRU_training_2018_2020.csv"       # Date, precip, tmin, tmax, srad, simdischarge, discharge
VAL_FILE  = GRU_DIR / "GRU_validation_2021.csv"          # same columns, independent validation year
OUT       = BASE / "Results" / "06b_hybrid_gru_training"

N_STEPS = 15                                             # look-back window (days)
TEST_SIZE = 0.3                                          # 70% training, 30% testing
SEED = 42

keras.utils.set_random_seed(SEED)
OUT.mkdir(parents=True, exist_ok=True)


#%% Functions
def sequences(df, n_steps):
    """Inputs of the last n_steps days (all columns but the last) and the target on the last day."""
    X, y = [], []
    for i in range(len(df) - n_steps):
        end = i + n_steps
        X.append(df.iloc[i:end, :-1].values)
        y.append(df.iloc[end - 1, -1])
    return np.array(X), np.array(y)


def metrics(o, p):
    o, p = np.ravel(o), np.ravel(p)
    return {"NSE": 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2),
            "RMSE": np.sqrt(np.mean((o - p) ** 2)),
            "MAE": np.mean(np.abs(o - p)),
            "PBIAS_%": 100 * np.sum(p - o) / np.sum(o),
            "R2": np.corrcoef(o, p)[0, 1] ** 2}


#%% Data, scaling and split
df = pd.read_csv(DATA_FILE, parse_dates=["Date"], index_col="Date")
X, y = sequences(df, N_STEPS)

scaler_X, scaler_y = MinMaxScaler(), MinMaxScaler()
X_s = scaler_X.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
y_s = scaler_y.fit_transform(y.reshape(-1, 1))
X_train, X_test, y_train, y_test = train_test_split(X_s, y_s, test_size=TEST_SIZE, random_state=SEED)
print(f"Training {len(X_train)}, testing {len(X_test)} sequences, {X.shape[-1]} inputs")

#%% Network
model = Sequential([
    Input(shape=(N_STEPS, X.shape[-1])),
    GRU(256, activation="relu", kernel_regularizer=l2(0.01), return_sequences=True),
    Dropout(0.2),
    GRU(128, return_sequences=True),
    Dropout(0.2),
    GRU(16),
    Dropout(0.2),
    Dense(1, activation="swish"),
])
model.compile(optimizer=Nadam(learning_rate=0.001), loss="mean_squared_error")
model.summary()

#%% Training with early stopping
early = EarlyStopping(monitor="val_loss", mode="min", patience=20, restore_best_weights=True,
                      start_from_epoch=50, verbose=1)
history = model.fit(X_train, y_train, epochs=150, batch_size=24, verbose=1,
                    validation_data=(X_test, y_test), callbacks=[early])

#%% Performance: training, testing and independent validation (2021)
rows, preds = [], {}
for name, Xs, ys in [("Training", X_train, y_train), ("Testing", X_test, y_test)]:
    o = scaler_y.inverse_transform(ys)
    p = scaler_y.inverse_transform(model.predict(Xs, verbose=0))
    rows.append({"Period": name, **metrics(o, p)})
    preds[name] = pd.DataFrame({"Observed": np.ravel(o), "Predicted": np.ravel(p)})

if VAL_FILE.exists():
    dv = pd.read_csv(VAL_FILE, parse_dates=["Date"], index_col="Date")
    Xv, yv = sequences(dv, N_STEPS)
    Xv = scaler_X.transform(Xv.reshape(-1, Xv.shape[-1])).reshape(Xv.shape)
    pv = scaler_y.inverse_transform(model.predict(Xv, verbose=0))
    rows.append({"Period": "Validation (2021)", **metrics(yv, pv)})
    preds["Validation"] = pd.DataFrame({"Date": dv.index[N_STEPS - 1:-1], "Observed": yv, "Predicted": np.ravel(pv)})

scores = pd.DataFrame(rows)
scores.round(3).to_csv(OUT / "GRU_performance.csv", index=False)
for name, d in preds.items():
    d.round({"Observed": 3, "Predicted": 3}).to_csv(OUT / f"Predictions_{name}.csv", index=False)
print(scores.round(3).to_string(index=False))

#%% Save the network and scalers (used by 07_gru_cmip6.py)
model.save(GRU_DIR / "Model_GRU.keras")
with open(GRU_DIR / "Scaler_GRU.pkl", "wb") as f:
    pickle.dump((scaler_X, scaler_y), f)
print(f"Saved: {GRU_DIR / 'Model_GRU.keras'}, {GRU_DIR / 'Scaler_GRU.pkl'}")

#%% Figure – training history and testing predictions
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
a1.plot(history.history["loss"], label="Training")
a1.plot(history.history["val_loss"], label="Testing")
a1.set_xlabel("Epoch"); a1.set_ylabel("MSE (scaled)"); a1.legend(); a1.grid(alpha=0.3, linestyle="--")
t = preds["Testing"]
lim = [0, max(t.max()) * 1.05]
a2.scatter(t.Observed, t.Predicted, s=8, color="#264653")
a2.plot(lim, lim, "k--", lw=0.8)
a2.set_xlabel("Observed discharge (m³/s)"); a2.set_ylabel("Predicted discharge (m³/s)")
a2.grid(alpha=0.3, linestyle="--")
fig.tight_layout()
fig.savefig(OUT / "Fig_GRU_training.png", dpi=300)
plt.show()
