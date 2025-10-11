from app import app

def test_health():
    client = app.test_client()
    resp = client.get('/api/health')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data.get('status') == 'healthy'

def test_validate_field():
    client = app.test_client()
    resp = client.post('/api/validate-field', json={'name': 'email', 'value': 'bad'})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['ok'] is False
    assert data['errors']

def test_analyze_application():
    client = app.test_client()
    payload = {
        "amount": 200.0,
        "income": 5000,
        "age": 30,
        "num_prior_frauds": 0,
        "ip_risk_score": 0.2,
        "device_trust_score": 0.7,
        "email_domain_risk": 0.2,
        "velocity_last_24h": 0,
        "country_mismatch": False
    }
    resp = client.post('/api/analyze-application', json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert 0.0 <= data['risk_score'] <= 1.0
    assert data['decision'] in {'approve', 'review', 'reject'}
