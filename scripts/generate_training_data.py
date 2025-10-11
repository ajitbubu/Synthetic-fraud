import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from joblib import dump

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def synth(n=5000, seed=42):
    rng = np.random.default_rng(seed)
    amount = rng.gamma(shape=2.0, scale=150.0, size=n)
    income = rng.normal(5000, 1500, n).clip(500, 20000)
    age = rng.integers(18, 80, n)
    num_prior_frauds = rng.poisson(0.2, n)
    ip_risk = rng.beta(2, 5, n)
    device_trust = rng.beta(5, 2, n)
    email_risk = rng.beta(2, 5, n)
    velocity = rng.poisson(1.0, n)
    country_mismatch = rng.integers(0, 2, n)

    p = (
        0.15*(amount/5000) +
        0.25*(num_prior_frauds>0) +
        0.2*ip_risk +
        0.15*email_risk +
        0.1*country_mismatch +
        0.05*(velocity>3) -
        0.1*device_trust -
        0.05*(income>7000)
    )
    p = 1/(1+np.exp(-3*(p-0.5)))
    y = rng.binomial(1, p.clip(0.01, 0.99))

    X = np.column_stack([amount, income, age, num_prior_frauds, ip_risk, device_trust, email_risk, velocity, country_mismatch])
    cols = ["amount","income","age","num_prior_frauds","ip_risk_score","device_trust_score","email_domain_risk","velocity_last_24h","country_mismatch"]
    import pandas as pd
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    return df

def train(df):
    X = df.drop(columns=["label"]).values
    y = df["label"].values
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:,1])
    print(f"AUC: {auc:.3f}")
    dump(clf, os.path.join(MODELS_DIR, "model.joblib"))
    print("Saved model to models/model.joblib")

if __name__ == "__main__":
    df = synth()
    train(df)
