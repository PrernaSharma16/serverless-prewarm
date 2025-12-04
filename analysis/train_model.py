import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib
import matplotlib.pyplot as plt
import os

df = pd.read_csv("../data/merged_dataset.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek

# Ensure all feature columns exist (fill missing with 0)
for col in ["latency_ms", "execution_duration_ms", "init_duration_ms",
            "request_count", "cpu_usage", "ram_usage"]:
    if col not in df.columns:
        df[col] = 0

X = df[[
    "latency_ms", "execution_duration_ms", "init_duration_ms",
    "request_count", "cpu_usage", "ram_usage", "hour", "day_of_week"
]].fillna(0)

# Use unified name across datasets
if "cold_start_flag" in df.columns:
    y = df["cold_start_flag"].fillna(0).astype(int)
elif "cold_start" in df.columns:
    y = df["cold_start"].fillna(0).astype(int)
else:
    raise KeyError("No cold_start column found in dataset!")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- Baseline Models ---
# Logistic Regression
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(X_train, y_train)
y_pred_lr = log_reg.predict(X_test)

print("Logistic Regression Results:")
print(classification_report(y_test, y_pred_lr))

# Decision Tree
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("Decision Tree Results:")
print(classification_report(y_test, y_pred_dt))

os.makedirs("../data/models", exist_ok=True)
joblib.dump(log_reg, "../data/models/log_reg.pkl")
joblib.dump(dt, "../data/models/decision_tree.pkl")
joblib.dump(scaler, "../data/models/scaler.pkl")

cm = confusion_matrix(y_test, y_pred_dt)
plt.imshow(cm, cmap="Blues")
plt.title("Decision Tree Confusion Matrix")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
