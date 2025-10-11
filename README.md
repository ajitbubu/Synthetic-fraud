# Synthetic Fraud Detection

AI-powered synthetic fraud detection demo with a Flask API and a React UI. 
It ships with scripts that generate synthetic training data and train an ensemble model.

![Syntegrity Frontend](docs/FrontEnd.png)

## Features

- **Real-time Field Validation**: Instant feedback on input fields with 500ms debounce
- **Identity Verification**: Cross-references SSN, name, email, and phone
- **Machine Learning Models**: 
  - Primary ensemble model loaded from `model.joblib`
  - Fallback Random Forest classifier with rule-based risk assessment
- **Test Data Generation**: Sample identities for testing and demonstration
- **Fraud Detection Types**:
  - Synthetic Identity Fraud
  - Frankenstein Fraud
  - Application Fraud
  - Velocity-based Fraud

## ML Models & Detection

### Model Architecture
1. **Primary Model**
   - Loaded from `models/model.joblib`
   - Ensemble of multiple classifiers
   - Handles 50+ features for fraud prediction

2. **Fallback Model**
   - Random Forest-based classifier
   - Activates when primary model fails to load
   - Implements rule-based risk scoring

### Feature Engineering
Over 50 features are extracted, including:

#### Core Identity
- Personal information validation
- Contact information analysis
- SSN verification and risk scoring
- Age and application patterns

#### Behavioral Analysis
- Application velocity (time between applications)
- Form fill patterns
- Device fingerprinting
- IP reputation and geolocation

#### Financial Indicators
- Income verification
- Amount to income ratio
- Payment history analysis
- Credit utilization patterns

#### Network Analysis
- Shared attributes with known fraud
- Social graph connections
- Association with risky entities

## API Endpoints

- `GET /api/health` - Health check and system status
- `POST /api/validate-field` - Validate a single form field in real-time
  ```json
  {
    "field_name": "email",
    "field_value": "test@example.com",
    "context": {"ssn": "123-45-6789"}
  }
  ```
- `POST /api/analyze-application` - Full application fraud analysis
- `GET /api/get-test-identities` - Get test identities for demo

## Detection Capabilities

### Identity Verification
- SSN-Name-Address matching
- Email/Phone validation
- Synthetic identity pattern detection

### Risk Assessment
- Real-time risk scoring (0-100)
- Decision recommendations (Approve/Review/Decline)
- Detailed fraud indicators

### Fraud Types Detected
1. **Synthetic Identity Fraud**
   - Mismatched identity elements
   - Fabricated personal information
   - Stolen SSN usage

2. **Frankenstein Fraud**
   - Mixed identity elements from multiple sources
   - Inconsistent personal details
   - Mismatched contact information

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Node.js 16+ (for frontend)
- pip 21.0+

### Backend Setup

1. Create and activate virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Generate training data and train initial models:
   ```bash
   python scripts/generate_training_data.py
   ```

4. Start the backend server:
   ```bash
   python backend/app.py
   ```

## 🏃‍♂️ Quick Start

### Running the Application

1. **Start Backend**:
   ```bash
   cd backend
   python app.py  # http://localhost:5000
   ```

2. **Start Frontend** (in a new terminal):
   ```bash
   cd frontend
   npm install
   npm start  # http://localhost:3000
   ```

3. **Run Tests**:
   ```bash
   # Unit tests
   pytest backend/test_app.py -v
   
   # API tests (requires server running)
   python backend/run_api_tests.py
   ```

### Using Docker (Recommended)

```bash
docker-compose up --build
```
This will start both frontend and backend services with proper configuration.

### Docker (Recommended)

```bash
docker-compose up --build
```

### Endpoints

- `GET /api/health` – health check
- `POST /api/validate-field` – simple real-time field validation
- `POST /api/analyze-application` – fraud risk scoring for an application
- `GET /api/get-test-identities` – sample test identities for demos

## 🔧 Model Management

### Retraining the Models

1. Generate new synthetic training data:
   ```bash
   python scripts/generate_training_data.py
   ```

2. Retrain the models:
   ```bash
   python scripts/retrain_models.py
   ```

### Testing

#### Unit Tests
```bash
cd backend
pytest -v
```

#### API Tests
```bash
python backend/run_api_tests.py
```

## 🛠️ Development

### Project Structure
```
syntegrity/
├── backend/               # Flask API
│   ├── app.py            # Main application
│   ├── identity_db.py    # Identity verification
│   ├── models/           # Trained models
│   └── tests/            # Test cases
├── frontend/             # React application
├── scripts/              # Data and model scripts
└── docs/                 # Documentation
```

### Environment Variables
Create a `.env` file in the root directory:
```env
FLASK_DEBUG=true
PORT=5000
MODEL_PATH=./models/model.joblib
```

## 📚 Documentation

For detailed API documentation, see [API_DOCS.md](docs/API_DOCS.md).

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built with ❤️ using Flask and React
- Special thanks to the open-source community for various libraries and tools
