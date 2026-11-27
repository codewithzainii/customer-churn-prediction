# ============================================================
#  STEP 2 — Flask API Server (Backend)
#  Endpoint: POST /predict
#  Returns:  Churn prediction (0 or 1) + probability
# ============================================================

from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# ── LOAD SAVED MODEL ARTIFACTS ───────────────────────────────
print("[Server] Loading model artifacts...")
model        = joblib.load("model/churn_model.pkl")
scaler       = joblib.load("model/scaler.pkl")
encoders     = joblib.load("model/encoders.pkl")
feature_cols = joblib.load("model/feature_cols.pkl")
print("[Server] All artifacts loaded ✓")
print(f"[Server] Expected features: {feature_cols}")


# ── HOME ROUTE ────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message" : "Churn Prediction API is running!",
        "endpoint": "POST /predict",
        "example_input": {
            "Age"              : 35,
            "Gender"           : "Male",
            "Tenure"           : 24,
            "Usage Frequency"  : 10,
            "Support Calls"    : 2,
            "Payment Delay"    : 5,
            "Subscription Type": "Standard",
            "Contract Length"  : "Monthly",
            "Total Spend"      : 500,
            "Last Interaction" : 15
        }
    })


# ── PREDICT ROUTE ─────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1. Get JSON data from client
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data provided"}), 400

        print(f"\n[Server] Received input: {data}")

        # 2. Encode categorical fields using saved encoders
        categorical_cols = ["Gender", "Subscription Type", "Contract Length"]
        for col in categorical_cols:
            if col not in data:
                return jsonify({"error": f"Missing field: {col}"}), 400
            try:
                data[col] = int(encoders[col].transform([data[col]])[0])
            except ValueError:
                valid = list(encoders[col].classes_)
                return jsonify({
                    "error": f"Invalid value for '{col}'. Valid options: {valid}"
                }), 400

        # 3. Build feature array in correct order
        try:
            features = [data[col] for col in feature_cols]
        except KeyError as e:
            return jsonify({"error": f"Missing field: {str(e)}"}), 400

        # 4. Scale the input
        features_scaled = scaler.transform([features])

        # 5. Predict
        prediction  = int(model.predict(features_scaled)[0])
        probability = model.predict_proba(features_scaled)[0]

        churn_prob    = round(float(probability[1]) * 100, 2)
        no_churn_prob = round(float(probability[0]) * 100, 2)

        result = {
            "prediction"       : prediction,
            "result"           : "Will Churn ⚠️" if prediction == 1 else "Will NOT Churn ✅",
            "churn_probability": f"{churn_prob}%",
            "safe_probability" : f"{no_churn_prob}%"
        }

        print(f"[Server] Prediction: {result['result']}")
        return jsonify(result), 200

    except Exception as e:
        print(f"[Server] Error: {str(e)}")
        return jsonify({"error": str(e)}), 500


# ── RUN SERVER ────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Churn Prediction — Flask API Server")
    print("  Running at: http://127.0.0.1:5000")
    print("  Press CTRL+C to stop")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)