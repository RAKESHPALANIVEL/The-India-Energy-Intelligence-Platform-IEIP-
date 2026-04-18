"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   IEIP — TRAIN & SAVE ALL MODELS INTO ONE SINGLE PKL FILE                  ║
║   Output : ieip_bundle.pkl  (contains ALL models + encoders + metadata)    ║
║   Run    : python train_model.py                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import joblib
import time
import warnings
import os
from sklearn.linear_model    import LinearRegression
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble        import IsolationForest, GradientBoostingClassifier
from sklearn.cluster         import KMeans

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  IEIP — TRAINING PIPELINE  →  ieip_bundle.pkl")
print("=" * 65)

# ── STEP 1: Load ──────────────────────────────────────────────────────────────
print("\n  [1/7] Loading dataset …")
df = pd.read_csv("industrial_energy_dataset.csv")
print(f"       ✓ {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"       ✓ Missing values : {df.isnull().sum().sum()}")

# ── STEP 2: Feature Engineering ───────────────────────────────────────────────
print("\n  [2/7] Feature engineering …")

target_mean         = df["electricity_consumption"].mean()
region_target_enc   = df.groupby("region")["electricity_consumption"].mean()
industry_target_enc = df.groupby("industry_type")["electricity_consumption"].mean()

df["region_enc"]   = df["region"].map(region_target_enc)
df["industry_enc"] = df["industry_type"].map(industry_target_enc)

FEATURES = ["region_enc", "industry_enc", "employees",
            "production_capacity", "temperature", "humidity", "renewable_supply"]
TARGET   = "electricity_consumption"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)
X_all_sc    = scaler.transform(X)

print(f"       ✓ Train: {len(X_train):,}  |  Test: {len(X_test):,}")

# ── STEP 3: Linear Regression ─────────────────────────────────────────────────
print("\n  [3/7] Training Linear Regression (best model) …")
lr = LinearRegression()
t0 = time.time()
lr.fit(X_train, y_train)
train_time = round(time.time() - t0, 4)

preds  = lr.predict(X_test)
r2     = r2_score(y_test, preds)
mae    = mean_absolute_error(y_test, preds)
rmse   = np.sqrt(mean_squared_error(y_test, preds))
mape   = np.mean(np.abs((y_test.values - preds) / y_test.values)) * 100
cv_r2  = cross_val_score(lr, X, y, cv=5, scoring="r2")

print(f"       ✓ R²={r2:.6f}  MAE={mae:.4f}  RMSE={rmse:.4f}  MAPE={mape:.4f}%  time={train_time}s")
print(f"       ✓ CV R² (5-fold): {cv_r2.mean():.6f} ± {cv_r2.std():.6f}")

# ── STEP 4: Shortage Classifier ───────────────────────────────────────────────
print("\n  [4/7] Training Shortage Risk Classifier …")
threshold             = y.quantile(0.75)
df["shortage_risk"]   = (df[TARGET] > threshold).astype(int)
y_cls                 = df["shortage_risk"]
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X, y_cls, test_size=0.2, random_state=42)
gbc = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
gbc.fit(Xc_tr, yc_tr)
cls_acc = (gbc.predict(Xc_te) == yc_te).mean()
print(f"       ✓ Accuracy: {cls_acc*100:.2f}%")

# ── STEP 5: K-Means Clustering ────────────────────────────────────────────────
print("\n  [5/7] K-Means Clustering (k=4) …")
km = KMeans(n_clusters=4, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(X_all_sc)
for c in range(4):
    cdf = df[df["cluster"] == c]
    print(f"       Cluster {c}: {len(cdf):,} units | Avg kWh={cdf[TARGET].mean():.0f} | Top={cdf['industry_type'].mode()[0]}")

# ── STEP 6: Isolation Forest ──────────────────────────────────────────────────
print("\n  [6/7] Isolation Forest Anomaly Detection …")
iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
df["anomaly"] = iso.fit_predict(X_all_sc)
n_anomaly = (df["anomaly"] == -1).sum()
print(f"       ✓ Anomalies: {n_anomaly:,} ({n_anomaly/len(df)*100:.1f}%)")

# ── STEP 7: Save EVERYTHING into ONE pkl ──────────────────────────────────────
print("\n  [7/7] Saving everything into ieip_bundle.pkl …")

bundle = {
    # ── trained models ────────────────────────────────────────────────────────
    "lr_model":              lr,
    "shortage_classifier":   gbc,
    "kmeans":                km,
    "isolation_forest":      iso,
    "scaler":                scaler,

    # ── encoders ──────────────────────────────────────────────────────────────
    "region_target_enc":     region_target_enc,
    "industry_target_enc":   industry_target_enc,
    "target_mean":           target_mean,

    # ── feature / target meta ─────────────────────────────────────────────────
    "features":              FEATURES,
    "target":                TARGET,
    "regions":               sorted(df["region"].unique().tolist()),
    "industries":            sorted(df["industry_type"].unique().tolist()),

    # ── performance metrics ───────────────────────────────────────────────────
    "metrics": {
        "r2":                round(float(r2), 6),
        "mae":               round(float(mae), 4),
        "rmse":              round(float(rmse), 4),
        "mape":              round(float(mape), 4),
        "train_time_s":      train_time,
        "cv_r2_mean":        round(float(cv_r2.mean()), 6),
        "cv_r2_std":         round(float(cv_r2.std()),  6),
        "cv_r2_folds":       cv_r2.tolist(),
        "cls_accuracy":      round(float(cls_acc), 4),
        "n_anomalies":       int(n_anomaly),
        "anomaly_pct":       round(n_anomaly / len(df) * 100, 2),
        "train_size":        int(len(X_train)),
        "test_size":         int(len(X_test)),
        "total_records":     int(len(df)),
        "threshold_q75":     round(float(threshold), 2),
    },

    # ── coefficients ──────────────────────────────────────────────────────────
    "coefficients": {
        "intercept": round(float(lr.intercept_), 4),
        **{f: round(float(c), 6) for f, c in zip(FEATURES, lr.coef_)}
    },

    # ── sample predictions (15 test points) ──────────────────────────────────
    "sample_actual":    y_test.values[:15].tolist(),
    "sample_predicted": lr.predict(X_test)[:15].tolist(),
}

joblib.dump(bundle, "ieip_bundle.pkl")
size_kb = os.path.getsize("ieip_bundle.pkl") / 1024
print(f"       ✓ ieip_bundle.pkl saved  ({size_kb:.1f} KB)")
print(f"\n       Bundle contains:")
for k in bundle:
    print(f"         → {k}")

print(f"""
{'='*65}
  ✅  TRAINING COMPLETE
  ALL models, encoders, metrics saved → ieip_bundle.pkl
  Now run:  streamlit run streamlit_app.py
{'='*65}
""")
