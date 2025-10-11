import requests

BASE = "http://localhost:5000/api"

def main():
    r = requests.get(f"{BASE}/health", timeout=5)
    print("Health:", r.json())

    payload = {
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
    r = requests.post(f"{BASE}/analyze-application", json=payload, timeout=10)
    print("Analysis:", r.json())

if __name__ == "__main__":
    main()
