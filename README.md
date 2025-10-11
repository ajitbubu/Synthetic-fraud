# Synthetic Fraud Detection

AI-powered synthetic fraud detection demo with a Flask API and a React UI. 
It ships with scripts that generate synthetic training data and train an ensemble model.

![Syntegrity Frontend](docs/FrontEnd.png)

# Synthetic Fraud Detection API

This is the backend API for the Synthetic Fraud Detection system. It provides real-time fraud detection for credit applications.

## Features

- Real-time field validation
- Identity verification
- Synthetic identity detection
- Frankenstein fraud detection
- Ensemble machine learning model
- Test data generation

## API Endpoints

- `GET /api/health` - Health check
- `POST /api/validate-field` - Validate a single form field
- `POST /api/analyze-application` - Analyze a complete application
- `GET /api/get-test-identities` - Get test identities for demo

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate

## Quickstart

```bash
# Backend (first time)
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ../scripts/generate_training_data.py  # creates data & trains model
python app.py  # http://localhost:5000/api/health
```

```bash
# Frontend
cd frontend
npm install
npm start  # http://localhost:3000
```

### Docker (Recommended)

```bash
docker-compose up --build
```

### Endpoints

- `GET /api/health` – health check
- `POST /api/validate-field` – simple real-time field validation
- `POST /api/analyze-application` – fraud risk scoring for an application
- `GET /api/get-test-identities` – sample test identities for demos

### Retraining

```bash
# Generate new synthetic data & retrain
python scripts/generate_training_data.py
python scripts/retrain_models.py
```

### Tests

```bash
cd backend
pytest -v
```

### License

MIT © 2025 Your Name
