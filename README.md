# Syntegrity: Advanced Fraud Detection System

Syntegrity is a comprehensive fraud detection system that combines behavioral biometrics, device fingerprinting, and machine learning to identify and prevent various types of online fraud in real-time.

![Syntegrity Architecture](docs/architecture.png)

## 🚀 Features

### Behavioral Biometrics
- **Mouse Dynamics Analysis**
  - Movement patterns and velocities
  - Click patterns and timing
  - Scroll behavior analysis
  - Interaction timing sequences

### Device Fingerprinting
- **Hardware & Software Profiling**
  - Browser and OS fingerprinting
  - Canvas and WebGL fingerprinting
  - Screen resolution and color depth
  - Installed fonts and plugins

### Machine Learning Models
- **Fraud Detection Models**
  - XGBoost for real-time predictions
  - Isolation Forest for anomaly detection
  - Random Forest as fallback model
  - Ensemble learning for improved accuracy

### Risk Assessment
- **Multi-factor Risk Scoring**
  - Behavioral anomaly detection
  - Device reputation scoring
  - Session risk analysis
  - Real-time threat assessment

## 🛠️ Installation

### Prerequisites
- Python 3.9+
- Node.js 16+
- PostgreSQL 13+
- Redis 6+

### Backend Setup

1. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install Python dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp backend/.env.example backend/.env
# Edit the .env file with your configuration
```

### Frontend Setup

1. Install Node.js dependencies:
```bash
cd frontend
npm install
```

2. Set up environment variables:
```bash
cp .env.example .env
# Edit the .env file with your API endpoints
```

## 🚀 Quick Start

1. Generate training data:
```bash
python backend/generate_training_data.py
```

2. Train the fraud detection model:
```bash
python backend/train_fraud_model.py
```

3. Start the backend server:
```bash
cd backend
flask run --port 5000
```

4. Start the frontend development server:
```bash
cd frontend
npm start
```

The application will be available at `http://localhost:3000`

## 🏗️ Project Structure

```
Syntegrity/
├── backend/                 # Backend API and services
│   ├── biometrics/          # Behavioral biometrics processing
│   ├── models/              # ML model definitions
│   ├── app.py               # Main Flask application
│   ├── train_fraud_model.py # Model training script
│   └── requirements.txt     # Python dependencies
│
├── frontend/                # React frontend
│   ├── public/              # Static files
│   └── src/                 # React components and logic
│
├── data/                    # Training data and models
│   ├── behavioral/          # Behavioral data samples
│   └── models/              # Trained model files
│
└── docs/                    # Documentation
```

## 🤖 Machine Learning Pipeline

### Model Architecture

#### 1. Model Types
- **XGBoost (Default)**
  - Gradient Boosting algorithm
  - Optimized for imbalanced datasets
  - Handles non-linear relationships effectively

- **Isolation Forest**
  - Anomaly detection focused
  - Identifies unusual patterns
  - Effective for detecting novel fraud patterns

- **Random Forest (Fallback)**
  - Ensemble of decision trees
  - Handles mixed data types well
  - Robust against overfitting

#### 2. Key Parameters
```python
# XGBoost
n_estimators=100
max_depth=5
learning_rate=0.1
subsample=0.8
colsample_bytree=0.8

# Isolation Forest
n_estimators=100
contamination=0.1

# Random Forest
n_estimators=100
max_depth=10
class_weight='balanced'
```

### Data Collection
- **Synthetic Data Generation**
  - Realistic user behavior simulation
  - Balanced class distribution
  - Diverse attack scenarios

- **Real-time Data**
  - User interaction tracking
  - Device fingerprinting
  - Network characteristics

### Feature Engineering

#### Behavioral Features
- **Temporal Patterns**
  - Action timing analysis
  - Session duration metrics
  - Event sequence analysis

- **Mouse Dynamics**
  - Movement speed and acceleration
  - Click patterns and timing
  - Scroll behavior analysis

- **Device Fingerprinting**
  - Browser characteristics
  - Screen properties
  - Network configuration
  - Installed plugins and fonts

### Model Training Process

1. **Data Preparation**
   - Load and clean training data
   - Handle missing values
   - Encode categorical variables

2. **Data Splitting**
   - 80/20 train-test split
   - Stratified sampling
   - Temporal validation

3. **Feature Scaling**
   - StandardScaler for normalization
   - Consistent scaling for inference

4. **Class Imbalance Handling**
   - SMOTE oversampling
   - Class weights
   - Stratified sampling

5. **Training**
   - Cross-validation
   - Early stopping
   - Hyperparameter tuning

6. **Evaluation**
   - Precision, Recall, F1-score
   - ROC-AUC
   - Confusion matrix
   - Feature importance analysis

### Model Persistence & Updates
- Joblib serialization
- Version control integration
- Seamless model updates
- A/B testing support

## 🔒 Security Features

- End-to-end encryption
- Secure session management
- Rate limiting and request validation
- Anomaly detection and alerting
- Audit logging

## 📊 Monitoring & Analytics

- Real-time dashboard
- Fraud pattern visualization
- Performance metrics
- Alert management

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions or support, please contact [Your Email]

---

<div align="center">
  Made with ❤️ by Your Team
</div>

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

### Installation & Setup

#### 1. Clone the Repository
```bash
git clone <repository-url>
cd Syntegrity
```

#### 2. Backend Setup

1. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Create the fraud detection model:**
   ```bash
   cd backend
   python create_ensemble_model.py
   ```

#### 3. Frontend Setup

1. **Install Node.js dependencies:**
   ```bash
   cd frontend
   npm install
   ```

## 🏃‍♂️ Running the Application

### Method 1: Using Makefile (Recommended)

1. **Start Backend** (in terminal 1):
   ```bash
   make run-backend
   ```
   The backend will start on `http://localhost:8002`

2. **Start Frontend** (in terminal 2):
   ```bash
   make run-frontend
   ```
   The frontend will start on `http://localhost:3000`

### Method 2: Manual Start

1. **Start Backend** (in terminal 1):
   ```bash
   cd backend
   python app.py
   ```
   ✅ Backend running on `http://localhost:8002`

2. **Start Frontend** (in terminal 2):
   ```bash
   cd frontend
   npm start
   ```
   ✅ Frontend running on `http://localhost:3000`

### Method 3: Using Docker (Recommended)

#### Quick Start with Docker
```bash
# Start all services
docker-compose up -d

# Or use the deployment script
./docker-deploy.sh up
```

#### Container Information
When running with Docker, the following containers will be created:

| Container Name | Service | Port | Status | Image |
|----------------|---------|------|--------|-------|
| `syntegrity-backend` | Backend API | 8002 | ✅ Running | `syntegrity-backend:latest` |
| `syntegrity-frontend` | Frontend Web | 3000 | ✅ Running | `syntegrity-frontend:latest` |

#### Docker Management Commands
```bash
# Check container status
docker-compose ps

# View logs
docker logs syntegrity-backend
docker logs syntegrity-frontend

# Follow logs in real-time
docker logs -f syntegrity-backend

# Stop containers
docker-compose down

# Restart containers
docker-compose restart

# Access container shell
docker exec -it syntegrity-backend /bin/bash
docker exec -it syntegrity-frontend /bin/sh
```

#### Health Checks
```bash
# Backend health check
curl http://localhost:8002/api/health

# Container health status
docker inspect syntegrity-backend --format='{{.State.Health.Status}}'
```

## 🔧 Verification

Once both services are running:

1. **Check Backend Health:**
   ```bash
   curl http://localhost:8002/api/health
   ```

2. **Access Frontend:**
   Open your browser to `http://localhost:3000`

3. **Test the Application:**
   - Fill out the fraud detection form
   - Submit an application
   - View real-time risk analysis

## 🧪 Testing

### Run Backend Tests
```bash
cd backend
python test_app.py
```

### Run API Tests (requires backend running)
```bash
cd backend
python run_api_tests.py
```

### Run Frontend Tests
```bash
cd frontend
npm test
```

## 🐳 Docker Deployment

### Quick Docker Setup

```bash
# Clone and start
git clone <repository-url>
cd Syntegrity
docker-compose up -d
```

### Container Architecture

The application runs in two main containers:

#### Backend Container (`syntegrity-backend`)
- **Image**: `syntegrity-backend:latest`
- **Port**: 8002
- **Health Check**: `/api/health`
- **Resources**: 2GB RAM limit, 1 CPU limit
- **Volumes**: 
  - `./models:/app/models` (ML models)
  - `./data:/app/data` (training data)
  - `backend_logs:/app/logs` (application logs)

#### Frontend Container (`syntegrity-frontend`)
- **Image**: `syntegrity-frontend:latest`
- **Port**: 3000 (mapped to 80 inside container)
- **Web Server**: Nginx
- **Resources**: 512MB RAM limit, 0.5 CPU limit

### Docker Hub Images

Pre-built images are available on Docker Hub:
- **Backend**: `ajitbubu/syntegrity-backend:latest`
- **Frontend**: `ajitbubu/syntegrity-frontend:latest`

### Environment Configuration

Create a `.env` file for custom configuration:
```bash
# Copy the example environment file
cp .env.example .env

# Edit with your settings
BACKEND_PORT=8002
FRONTEND_PORT=3000
SECRET_KEY=your-secret-key
```

### Production Deployment

For production, use the production compose file:
```bash
docker-compose -f docker-compose.prod.yml up -d
```

### Endpoints

- `GET /api/health` – health check
- `POST /api/validate-field` – simple real-time field validation
- `POST /api/analyze-application` – fraud risk scoring for an application
- `GET /api/get-test-identities` – sample test identities for demos

## 🔧 Troubleshooting

### Common Issues

#### Backend Issues

**1. `FEATURE_EXTRACTION_ERROR`**
- **Cause:** Missing or corrupted model file
- **Solution:** 
  ```bash
  cd backend
  python create_ensemble_model.py
  ```

**2. `Port 8002 already in use`**
- **Cause:** Another process is using the port
- **Solution:**
  ```bash
  # Find and kill the process
  lsof -ti:8002 | xargs kill -9
  # Or use a different port
  PORT=8003 python app.py
  ```

**3. `ModuleNotFoundError`**
- **Cause:** Missing Python dependencies
- **Solution:**
  ```bash
  pip install -r requirements.txt
  ```

#### Frontend Issues

**1. `Proxy error: Could not proxy request`**
- **Cause:** Backend server is not running
- **Solution:** Make sure backend is running on port 8002
  ```bash
  cd backend && python app.py
  ```

**2. `npm install` fails**
- **Cause:** Node.js version compatibility
- **Solution:** Use Node.js 16+ or try:
  ```bash
  npm install --legacy-peer-deps
  ```

**3. Frontend won't start**
- **Cause:** Port 3000 is in use
- **Solution:**
  ```bash
  # Kill process on port 3000
  lsof -ti:3000 | xargs kill -9
  # Or start on different port
  PORT=3001 npm start
  ```

#### Docker Issues

**1. Container not found: `syntegrity-backend`**
- **Cause:** Containers not started with docker-compose
- **Solution:**
  ```bash
  docker-compose up -d
  # Or use deployment script
  ./docker-deploy.sh up
  ```

**2. `docker-compose` command not found**
- **Cause:** Docker Compose not installed
- **Solution:** Install Docker Desktop or Docker Compose CLI

**3. Container keeps restarting**
- **Cause:** Application error or missing dependencies
- **Solution:**
  ```bash
  # Check container logs
  docker logs syntegrity-backend
  docker logs syntegrity-frontend
  
  # Rebuild containers
  docker-compose up --build
  ```

**4. Port conflicts in Docker**
- **Cause:** Host ports already in use
- **Solution:**
  ```bash
  # Change ports in .env file
  BACKEND_PORT=8003
  FRONTEND_PORT=3001
  
  # Or stop conflicting services
  docker ps  # Find conflicting containers
  docker stop <container-name>
  ```

### Development Tips

- **Always start backend before frontend** to avoid proxy errors
- **Check console logs** for detailed error messages
- **Use browser dev tools** to inspect network requests
- **Verify model file exists** at `models/model.joblib`
- **Use Docker for consistent environment** across different machines
- **Check container health** with `docker-compose ps`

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

## 📋 Quick Reference

### Essential Commands

| Task | Local Development | Docker |
|------|-------------------|--------|
| **Start Backend** | `cd backend && python app.py` | `docker-compose up -d` |
| **Start Frontend** | `cd frontend && npm start` | `./docker-deploy.sh up` |
| **View Logs** | Check terminal output | `docker logs syntegrity-backend` |
| **Stop Services** | `Ctrl+C` | `docker-compose down` |
| **Restart Services** | Restart terminals | `docker-compose restart` |
| **Check Status** | Check terminal/browser | `docker-compose ps` |

### Container Management

| Task | Command |
|------|---------|
| **Start All Containers** | `docker-compose up -d` |
| **Stop All Containers** | `docker-compose down` |
| **View Container Status** | `docker-compose ps` |
| **View Backend Logs** | `docker logs syntegrity-backend` |
| **View Frontend Logs** | `docker logs syntegrity-frontend` |
| **Follow Logs** | `docker logs -f syntegrity-backend` |
| **Access Backend Shell** | `docker exec -it syntegrity-backend /bin/bash` |
| **Access Frontend Shell** | `docker exec -it syntegrity-frontend /bin/sh` |
| **Rebuild Containers** | `docker-compose up --build` |
| **Clean Everything** | `./docker-deploy.sh clean` |

### Development Commands

| Task | Command |
|------|---------|
| **Create Model** | `cd backend && python create_ensemble_model.py` |
| **Run Tests** | `cd backend && python test_app.py` |
| **Install Backend Deps** | `pip install -r requirements.txt` |
| **Install Frontend Deps** | `cd frontend && npm install` |
| **Check Backend Health** | `curl http://localhost:8002/api/health` |
| **Kill Port Process** | `lsof -ti:PORT | xargs kill -9` |

### Default Ports & Access
- **Backend API:** `http://localhost:8002`
- **Frontend App:** `http://localhost:3000`
- **Health Check:** `http://localhost:8002/api/health`

### Container Names
- **Backend Container:** `syntegrity-backend`
- **Frontend Container:** `syntegrity-frontend`
- **Network:** `syntegrity-network`

### Key Files
- **Backend Entry:** `backend/app.py`
- **Frontend Entry:** `frontend/src/App.jsx`
- **Model File:** `models/model.joblib`
- **Docker Compose:** `docker-compose.yml`
- **Environment:** `.env` (copy from `.env.example`)
- **Dependencies:** `requirements.txt`, `frontend/package.json`

## 🙏 Acknowledgments

- Built with ❤️ using Flask and React
- Special thanks to the open-source community for various libraries and tools
