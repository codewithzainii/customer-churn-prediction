

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

print("=" * 55)
print("  CUSTOMER CHURN PREDICTION")
print("=" * 55)

df = pd.read_csv("customer_churn_dataset.csv")
print(f"\n[1] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

missing = df.isnull().sum().sum()
print(f"Missing values: {missing} (none — dataset is clean ✓)")

categorical_cols = ["Gender", "Subscription Type", "Contract Length"]
encoders = {} 

print(f"\nEncoding categorical columns: {categorical_cols}")
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le
    print(f"    {col}: {list(le.classes_)} → {list(range(len(le.classes_)))}")

# ── 4. SPLIT FEATURES & TARGET ────────────────────────────────
X = df.drop(columns=["Churn"])   
y = df["Churn"]                  

print(f"\n[4] Features (X): {X.columns.tolist()}")
print(f"    Target  (y): Churn  →  0 = Stays, 1 = Leaves")

# ── 5. SCALE NUMERIC FEATURES ────────────────────────────────
#  StandardScaler makes all numbers have mean=0, std=1
#  This helps the model treat all features fairly

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"\n[5] Features scaled with StandardScaler ✓")

# ── 6. TRAIN / TEST SPLIT ─────────────────────────────────────
#  80% data for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"\n[6] Train/Test Split (80/20):")
print(f"    Training samples : {len(X_train)}")
print(f"    Testing  samples : {len(X_test)}")

# ── 7. TRAIN THE MODEL ────────────────────────────────────────
print(f"\n[7] Training Random Forest Classifier...")
model = RandomForestClassifier(
    n_estimators=100,   # 100 decision trees
    random_state=42
)
model.fit(X_train, y_train)
print(f"    Training complete ✓")

# ── 8. EVALUATE THE MODEL ─────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n[8] Model Evaluation on Test Set:")
print(f"    Accuracy : {acc * 100:.2f}%")
print(f"\n    Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=["No Churn (0)", "Churn (1)"]))

cm = confusion_matrix(y_test, y_pred)
print(f"    Confusion Matrix:")
print(f"                  Predicted No  Predicted Yes")
print(f"    Actual No  :  {cm[0][0]:>12}  {cm[0][1]:>13}")
print(f"    Actual Yes :  {cm[1][0]:>12}  {cm[1][1]:>13}")

# ── 9. SAVE MODEL & ARTIFACTS ────────────────────────────────
#  We save everything Flask needs to make predictions later

os.makedirs("model", exist_ok=True)

joblib.dump(model,    "model/churn_model.pkl")
joblib.dump(scaler,   "model/scaler.pkl")
joblib.dump(encoders, "model/encoders.pkl")

# Save the feature column names (order matters for prediction)
feature_cols = X.columns.tolist()
joblib.dump(feature_cols, "model/feature_cols.pkl")

print(f"\n[9] Saved to /model/ folder:")
print(f"    churn_model.pkl  — trained Random Forest model")
print(f"    scaler.pkl       — StandardScaler for new inputs")
print(f"    encoders.pkl     — LabelEncoders for text columns")
print(f"    feature_cols.pkl — feature column order")

print(f"\n{'='*55}")
print(f"{'='*55}\n")