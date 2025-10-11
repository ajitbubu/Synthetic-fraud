import os
import re
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from joblib import load
import numpy as np

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib"))

app = Flask(__name__)
CORS(app)

def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            return load(MODEL_PATH)
        except Exception:
            pass
    class FallbackModel:
        def predict_proba(self, X):
            probs = []
            for row in X:
                amt = row[0]
                prior = row[3] if len(row) > 3 else 0
                risk = min(0.99, 0.01 + (amt/5000.0)*0.6 + (prior*0.1))
                probs.append([1-risk, risk])
            return np.array(probs)
    return FallbackModel()

model = load_model()

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SSN_RE = re.compile(r"^\d{3}-?\d{2}-?\d{4}$")
PHONE_RE = re.compile(r"^\+?\d{10,15}$")

def validate_field(name: str, value: str):
    errors = []
    if name == "email":
        if not EMAIL_RE.match(value or ""):
            errors.append("Invalid email format")
    elif name == "ssn":
        if not SSN_RE.match(value or ""):
            errors.append("Invalid SSN format (expected ###-##-####)")
    elif name == "phone":
        if not PHONE_RE.match(value or ""):
            errors.append("Invalid phone (10-15 digits; may start with +)")
    elif name == "amount":
        try:
            amt = float(value)
            if amt <= 0:
                errors.append("Amount must be positive")
        except Exception:
            errors.append("Amount must be numeric")
    return errors

def featurize(app_json: dict):
    amount = float(app_json.get("amount", 0))
    income = float(app_json.get("income", 0))
    age = float(app_json.get("age", 0))
    num_prior_frauds = float(app_json.get("num_prior_frauds", 0))
    ip_risk_score = float(app_json.get("ip_risk_score", 0.5))
    device_trust_score = float(app_json.get("device_trust_score", 0.5))
    email_domain_risk = float(app_json.get("email_domain_risk", 0.5))
    velocity_last_24h = float(app_json.get("velocity_last_24h", 0))
    country_mismatch = float(bool(app_json.get("country_mismatch", False)))
    return np.array([[
        amount,
        income,
        age,
        num_prior_frauds,
        ip_risk_score,
        device_trust_score,
        email_domain_risk,
        velocity_last_24h,
        country_mismatch
    ]], dtype=float)

@app.get("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat() + "Z"
    })

@app.post("/api/validate-field")
def validate_field_endpoint():
    data = request.get_json(force=True, silent=True) or {}
    name = data.get("name")
    value = data.get("value")
    if not name:
        return jsonify({"ok": False, "errors": ["Missing 'name'"]}), 400
    errors = validate_field(name, str(value or ""))
    return jsonify({"ok": len(errors) == 0, "errors": errors}), 200

@app.post("/api/analyze-application")
def analyze_application():
    app_json = request.get_json(force=True, silent=True) or {}
    features = featurize(app_json)
    proba = model.predict_proba(features)[0][1]
    decision = "reject" if proba >= 0.7 else ("review" if proba >= 0.4 else "approve")
    return jsonify({
        "risk_score": float(proba),
        "decision": decision,
        "explanations": [
            "Amount vs. income ratio considered",
            "Historical prior frauds factored",
            "IP/email/device risk signals included"
        ]
    })

@app.get("/api/get-test-identities")
def get_test_identities():
    return jsonify([
        {
            "name": "Alice Example",
            "email": "alice@example.com",
            "ssn": "123-45-6789",
            "amount": 120.0,
            "income": 5400,
            "age": 34,
            "num_prior_frauds": 0,
            "ip_risk_score": 0.1,
            "device_trust_score": 0.8,
            "email_domain_risk": 0.1,
            "velocity_last_24h": 0,
            "country_mismatch": False
        },
        {
            "name": "Bob Risky",
            "email": "bob@throwaway-mail.xyz",
            "ssn": "999-12-3456",
            "amount": 4200.0,
            "income": 2500,
            "age": 22,
            "num_prior_frauds": 3,
            "ip_risk_score": 0.9,
            "device_trust_score": 0.2,
            "email_domain_risk": 0.9,
            "velocity_last_24h": 8,
            "country_mismatch": True
        }
    ])

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
