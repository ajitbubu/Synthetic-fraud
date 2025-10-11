# API Documentation

## Base URL
`http://localhost:5000/api`

## Endpoints

### GET /api/health
Health check endpoint

**Response**
```json
{ "status": "healthy", "timestamp": "2025-01-01T00:00:00Z" }
```

---

### POST /api/validate-field
Real-time server-side validation for specific fields.

**Request**
```json
{ "name": "email", "value": "user@example.com" }
```

**Response**
```json
{ "ok": true, "errors": [] }
```

Supported `name` values: `email`, `ssn`, `phone`, `amount`.

---

### POST /api/analyze-application
Compute a fraud risk score and decision for an application.

**Request**
```json
{
  "amount": 120.0,
  "income": 5400,
  "age": 34,
  "num_prior_frauds": 0,
  "ip_risk_score": 0.1,
  "device_trust_score": 0.8,
  "email_domain_risk": 0.1,
  "velocity_last_24h": 0,
  "country_mismatch": false
}
```

**Response**
```json
{
  "risk_score": 0.17,
  "decision": "approve",
  "explanations": ["Amount vs. income ratio considered"]
}
```

---

### GET /api/get-test-identities
Get sample identities for quick demos.

**Response**
```json
[
  { "name": "Alice Example", "email": "alice@example.com", "ssn": "123-45-6789", "amount": 120.0, "income": 5400, "age": 34, "num_prior_frauds": 0, "ip_risk_score": 0.1, "device_trust_score": 0.8, "email_domain_risk": 0.1, "velocity_last_24h": 0, "country_mismatch": false }
]
```
