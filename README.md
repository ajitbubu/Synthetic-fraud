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

## 🔍 Feature Engineering

Over 80+ features are extracted and analyzed to detect synthetic fraud. Here's a comprehensive breakdown:

### Core Identity Features

#### Personal Information
- **Name Analysis**
  - First name (length, format, commonality)
  - Last name (length, format, commonality)
  - Full name consistency checks
  - Name similarity across applications
  - Common fake name detection

#### Contact Information
- **Email Analysis**
  - Domain reputation and age
  - Username patterns and entropy
  - Disposable/temporary email detection
  - Domain registration details
  - Email age and activity history

- **Phone Verification**
  - Number formatting and validation
  - Carrier and line type (mobile/landline/VoIP)
  - Number porting history
  - Time-in-service analysis
  - Disposable phone number detection

- **Address Validation**
  - USPS address verification
  - Address type (residential/commercial)
  - Address age and history
  - Geocoding and standardization
  - High-risk address patterns

#### Social Security Number (SSN) Analysis
- Format validation (###-##-####)
- Issue date estimation (first 3 digits)
- State of issuance verification
- Deceased/Invalid SSN checks
- Known fraudulent SSN database
- SSN issuance era validation
- Age-SSN correlation
- Fraud pattern matching

### Application Behavior Features

#### Temporal Analysis
- Time of day application submitted
- Day of week patterns
- Timezone consistency
- Application duration
- Time since last application
- Multiple application velocity
- Historical application patterns

#### Device & Network Intelligence
- **IP Analysis**
  - Geographic location
  - IP reputation score
  - Proxy/VPN/Tor detection
  - Hosting provider checks
  - ASN and organization data
  - IP velocity (geographic jumps)

- **Device Fingerprinting**
  - Browser fingerprint
  - Device characteristics
  - Screen resolution
  - Installed fonts
  - Timezone settings
  - WebGL rendering
  - Canvas fingerprinting

- **Behavioral Biometrics**
  - Keystroke dynamics
  - Mouse movements
  - Touchscreen interactions
  - Scroll behavior
  - Form fill patterns
  - Copy-paste detection
  - Typing speed and rhythm

### Financial Features

#### Income & Transaction Analysis
- Stated income verification
- Income to debt ratio
- Requested loan amount
- Amount to income ratio
- Payment history analysis
- Transaction patterns
- Cash flow analysis
- Asset verification

#### Credit History
- Credit score analysis
- Credit age and history
- Credit utilization ratio
- Recent credit inquiries
- Derogatory marks
- Account mix and types
- Payment history patterns
- Credit limit analysis

### Derived Risk Indicators

#### Risk Scoring
- **Multi-factor Risk Assessment**
  - Email risk score (0-100)
  - Phone risk score (0-100)
  - Address risk score (0-100)
  - Device risk score (0-100)
  - IP risk score (0-100)
  - Behavioral risk score (0-100)
  - Synthetic identity risk index

#### Pattern Recognition
- **Cross-field Analysis**
  - Name-address-phone correlation
  - Email-username consistency
  - SSN-name-age consistency
  - Address-IP geolocation correlation
  - Device-browser-OS consistency

- **Velocity Checks**
  - Application frequency
  - Multiple identity attempts
  - Rapid field completion
  - Unusual navigation patterns
  - Multiple declined applications

### Geospatial Intelligence
- **Location Analysis**
  - Distance from home to IP location
  - Billing to shipping distance
  - Unusual location patterns
  - High-risk geographic areas
  - Timezone vs. IP location
  - Previous location history
  - Mobile device location data

### Network Graph Analysis
- **Entity Resolution**
  - Shared attributes with known fraud
  - Social graph connections
  - Device graph analysis
  - Network clustering
  - Association with risky entities
  - Fraud ring detection
  - Collusive fraud patterns

## 🧠 Model Architecture

The system employs a multi-layered defense strategy:

### 1. Primary Detection Layer
- **Ensemble Model**
  - XGBoost classifier (70% weight)
  - LightGBM classifier (20% weight)
  - Neural Network (10% weight)
  - Output: Probability score (0-1)

- **Feature Importance**
  - Top 20 features account for 85% of predictive power
  - Non-linear feature interactions
  - Automated feature selection

### 2. Rule-based Layer
- **Business Rules Engine**
  - Hard blocks for known fraud patterns
  - Velocity-based rules
  - Manual review triggers
  - Regulatory compliance checks

### 3. Anomaly Detection
- **Isolation Forest**
  - Identifies novel attack patterns
  - Unsupervised learning
  - Adaptive thresholding

### 4. Ensemble Scoring
- **Weighted Average**
  - Model prediction: 60%
  - Rule violations: 25%
  - Anomaly score: 15%
  - Final risk score: 0-1000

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
