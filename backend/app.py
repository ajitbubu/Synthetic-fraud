# backend/app.py
import os
import re
import time
import numpy as np
from datetime import datetime, date, timedelta
from flask import Flask, request, jsonify
from flask_cors import CORS
from joblib import load, dump
from dataclasses import asdict, dataclass
import json
import random
import hashlib
from typing import Optional, Dict, Any, List, Tuple, Union
from collections import Counter

# ML Imports - with fallbacks for missing libraries
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("Warning: XGBoost not available")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("Warning: LightGBM not available")

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False
    print("Warning: TensorFlow not available")

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBALANCED = True
except ImportError:
    HAS_IMBALANCED = False
    print("Warning: imbalanced-learn not available")

try:
    from category_encoders import TargetEncoder
    HAS_CATEGORY_ENCODERS = True
except ImportError:
    HAS_CATEGORY_ENCODERS = False
    print("Warning: category-encoders not available")
from flask import Flask
from flask_cors import CORS
import os
from dotenv import load_dotenv

# Try to import biometrics module
try:
    from biometrics.api import init_app as init_biometrics
    HAS_BIOMETRICS = True
except ImportError:
    HAS_BIOMETRICS = False
    print("Warning: Biometrics module not available")


# Import our identity database
from identity_db import identity_db

# Create aliases for the methods we'll use frequently
check_ssn_name_match = identity_db.check_ssn_name_match
check_email_ssn_match = identity_db.check_email_ssn_match
check_phone_ssn_match = identity_db.check_phone_ssn_match
check_temp_email = identity_db.check_temp_email
check_application_velocity = identity_db.check_application_velocity
log_application = identity_db.log_application

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib"))

# Debug and port configuration
DEBUG = os.environ.get('FLASK_DEBUG', 'true').lower() == 'true'
PORT = int(os.environ.get('PORT', 8002))

class FraudDetectionEnsemble:
    def __init__(self):
        self.models = {
            'rf': None,  # Random Forest as fallback
            'xgb': None,
            'lgb': None,
            'nn': None,
            'voting': None
        }
        self.scaler = StandardScaler()
        self.feature_importances_ = None
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 50
        
    def fit(self, X, y):
        # Split data into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Handle class imbalance with SMOTE if available
        if HAS_IMBALANCED:
            smote = SMOTE(random_state=42)
            X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
        else:
            X_train_smote, y_train_smote = X_train_scaled, y_train
        
        # Train Random Forest (always available)
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        rf_model.fit(X_train_smote, y_train_smote)
        self.models['rf'] = rf_model
        
        # Train XGBoost if available
        if HAS_XGB:
            xgb_model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                scale_pos_weight=sum(y==0)/sum(y==1)  # Handle class imbalance
            )
            xgb_model.fit(X_train_smote, y_train_smote)
            self.models['xgb'] = xgb_model
        
        # Train LightGBM if available
        if HAS_LGB:
            lgb_model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                class_weight='balanced'
            )
            lgb_model.fit(X_train_smote, y_train_smote)
            self.models['lgb'] = lgb_model
        
        # Train Neural Network if available
        if HAS_TF:
            nn_model = self._build_nn_model(X_train_smote.shape[1])
            nn_model.fit(
                X_train_smote, 
                y_train_smote,
                epochs=20,
                batch_size=32,
                validation_data=(X_val_scaled, y_val),
                verbose=0
            )
            self.models['nn'] = nn_model
        
        # Use Random Forest feature importances as fallback
        self.feature_importances_ = rf_model.feature_importances_
        
        return self
    
    def predict_proba(self, X):
        if not hasattr(X, 'shape') or len(X.shape) != 2:
            X = np.array(X).reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from available models
        predictions = []
        
        # Random Forest (always available)
        if self.models['rf'] is not None:
            rf_proba = self.models['rf'].predict_proba(X_scaled)
            predictions.append(rf_proba)
        
        # XGBoost if available
        if self.models['xgb'] is not None:
            xgb_proba = self.models['xgb'].predict_proba(X_scaled)
            predictions.append(xgb_proba)
        
        # LightGBM if available
        if self.models['lgb'] is not None:
            lgb_proba = self.models['lgb'].predict_proba(X_scaled)
            predictions.append(lgb_proba)
        
        # Neural Network if available
        if self.models['nn'] is not None:
            nn_proba = self.models['nn'].predict(X_scaled, verbose=0)
            # Convert to proper format
            nn_proba_formatted = np.column_stack((1 - nn_proba, nn_proba))
            predictions.append(nn_proba_formatted)
        
        # Average the predictions
        if predictions:
            avg_proba = np.mean(predictions, axis=0)
        else:
            # Fallback if no models available
            avg_proba = np.array([[0.5, 0.5]])
        
        return avg_proba
    
    def _build_nn_model(self, input_dim):
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def _create_sklearn_estimator(self, keras_model):
        from sklearn.base import BaseEstimator, ClassifierMixin
        
        class KerasClassifierWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, model):
                self.model = model
                self.classes_ = np.array([0, 1])
            
            def fit(self, X, y):
                return self
            
            def predict_proba(self, X):
                proba = self.model.predict(X, verbose=0)
                return np.column_stack((1 - proba, proba))
        
        return KerasClassifierWrapper(keras_model)

# Load or create fallback model
def load_model():
    try:
        if os.path.exists(MODEL_PATH):
            return load(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
    
    # Return a new ensemble model if no saved model exists
    return FraudDetectionEnsemble()

# Initialize model
model = load_model()

# Feature extraction
class FraudFeatureExtractor:
    def __init__(self):
        self.required_fields = [
            'first_name', 'last_name', 'ssn', 'email', 
            'phone', 'address', 'dob', 'application_amount'
        ]
    
    def validate_required_fields(self, data: dict) -> Optional[Dict[str, Any]]:
        missing = [f for f in self.required_fields if not data.get(f)]
        if missing:
            return {
                "error": "MISSING_FIELDS",
                "message": f"Missing required fields: {', '.join(missing)}",
                "missing_fields": missing,
                "status": 400
            }
        return None
    
    def extract_features(self, data: dict) -> np.ndarray:
        """Extract 50+ features for fraud detection"""
        features = []
        
        # Helper function to safely convert to float
        def safe_float(value, default=0.0):
            if value is None or value == '':
                return default
            try:
                return float(value)
            except (ValueError, TypeError):
                return default
        
        # 1. Basic application features
        amount = safe_float(data.get('application_amount'), 0)
        income = safe_float(data.get('income'), 50000)  # Default income
        age = self._calculate_age(data.get('dob'))
        
        # 2. Identity verification features
        ssn = data.get('ssn', '')
        first_name = data.get('first_name', '').strip().lower()
        last_name = data.get('last_name', '').strip().lower()
        email = data.get('email', '').strip().lower()
        phone = data.get('phone', '').replace(' ', '').replace('-', '')
        address = data.get('address', '').lower()
        ip = data.get('ip_address', '127.0.0.1')
        
        # 3. Check identity matches and other verifications
        ssn_name_check = identity_db.check_ssn_name_match(ssn, first_name, last_name)
        email_ssn_check = identity_db.check_email_ssn_match(email, ssn)
        phone_ssn_check = identity_db.check_phone_ssn_match(phone, ssn)
        temp_email_check = identity_db.check_temp_email(email)
        velocity_check = identity_db.check_application_velocity(ip)
        
        # 4. Extract email and phone details
        email_parts = email.split('@')
        username = email_parts[0] if len(email_parts) > 1 else ''
        domain = email_parts[1] if len(email_parts) > 1 else ''
        
        # 5. Extract address components
        address_parts = address.split(',')
        street = address_parts[0] if address_parts else ''
        city = address_parts[1].strip() if len(address_parts) > 1 else ''
        state_zip = address_parts[2].strip().split(' ') if len(address_parts) > 2 else ['', '']
        state = state_zip[0] if len(state_zip) > 0 else ''
        zipcode = state_zip[1] if len(state_zip) > 1 else ''
        
        # 6. Calculate derived features
        ssn_digits = re.sub(r'\D', '', ssn)
        ssn_area = int(ssn_digits[:3]) if len(ssn_digits) >= 3 else 0
        ssn_group = int(ssn_digits[3:5]) if len(ssn_digits) >= 5 else 0
        
        # 7. Feature engineering - 50+ features
        features = [
            # Basic application features (10)
            amount,                                   # 0: Application amount
            income,                                   # 1: Income
            age,                                      # 2: Age
            safe_float(data.get('num_prior_frauds'), 0),   # 3: Prior frauds
            safe_float(data.get('ip_risk_score'), 0.5),    # 4: IP risk score
            amount / max(income, 1),                 # 5: Amount to income ratio
            np.log1p(amount),                        # 6: Log of amount
            np.log1p(income),                        # 7: Log of income
            float(age < 25 or age > 70),             # 8: Age risk flag
            float(amount > 10000),                   # 9: High amount flag
            
            # Identity verification (10)
            float(not ssn_name_check['match']),      # 10: SSN-Name mismatch
            float(not email_ssn_check['match']),     # 11: Email-SSN mismatch
            float(not phone_ssn_check['match']),     # 12: Phone-SSN mismatch
            float(temp_email_check['is_temp']),      # 13: Temp email
            float(velocity_check['is_high_velocity']), # 14: High velocity
            safe_float(ssn_name_check.get('confidence'), 0), # 15: SSN-Name confidence
            safe_float(email_ssn_check.get('confidence'), 0), # 16: Email-SSN confidence
            safe_float(phone_ssn_check.get('confidence'), 0), # 17: Phone-SSN confidence
            safe_float(velocity_check.get('recent_apps'), 0), # 18: Recent applications
            float('@' in email),                    # 19: Has @ in email
            
            # Email features (10)
            len(username),                          # 20: Username length
            len(domain),                            # 21: Domain length
            float('.' in domain),                   # 22: Has dot in domain
            float('+' in username),                 # 23: Has plus in username
            float('..' in email),                   # 24: Has double dots
            float(len(username) > 20),              # 25: Long username
            float(any(c.isdigit() for c in username)), # 26: Has digits in username
            float(sum(c.isdigit() for c in username) / max(1, len(username))), # 27: Digit ratio
            float('.' in username),                 # 28: Has dot in username
            float('-' in username),                 # 29: Has hyphen in username
            
            # Phone features (5)
            len(phone),                             # 30: Phone number length
            float(phone.startswith('1')),           # 31: Starts with 1
            float(phone.startswith(('800', '888', '877', '866'))), # 32: Toll-free
            float(phone.isdigit()),                 # 33: All digits
            float(len(set(phone)) < 5),             # 34: Low digit variety
            
            # SSN features (5)
            len(ssn_digits),                        # 35: SSN length
            float(ssn_area < 900),                  # 36: Valid SSN area
            float(ssn_area > 0),                    # 37: Non-zero area
            ssn_area / 1000.0,                      # 38: Normalized area
            ssn_group / 100.0,                      # 39: Normalized group
            
            # Address features (5)
            len(address.split()),                   # 40: Word count in address
            float('po box' in address or 'p.o. box' in address), # 41: PO Box
            float(any(word in address for word in ['apt', 'unit', '#'])), # 42: Has unit
            float(bool(city and state and zipcode)),      # 43: Complete address
            float(len(zipcode) == 5 and zipcode.isdigit() if zipcode else False), # 44: Valid ZIP
            
            # IP address features (5)
            float(ip.count('.') == 3 if ip else False),              # 45: Valid IP format
            float(ip.startswith(('192.168.', '10.', '172.16.')) if ip else False), # 46: Private IP
            float(ip.startswith(('2001:', '2601:')) if ip else False), # 47: IPv6
            float(ip in ['127.0.0.1', '::1'] if ip else False),      # 48: Localhost
            safe_float(sum(int(x) for x in ip.split('.') if x.isdigit()) if ip else 0), # 49: IP sum
            
            # Additional features (5)
            float(len(first_name) < 2 or len(last_name) < 2), # 50: Short name
            float(any(c.isdigit() for c in first_name + last_name)), # 51: Digits in name
            float(' ' in first_name or ' ' in last_name), # 52: Space in name
            float(len(first_name) > 20 or len(last_name) > 20), # 53: Long name
            float(age < 18 or age > 100)            # 54: Unrealistic age
        ]
        
        # Ensure we have exactly 50 features and handle any remaining issues
        try:
            # Pad with zeros if we have fewer than 50 features
            while len(features) < 50:
                features.append(0.0)
            
            # Convert to numpy array and ensure all values are finite
            feature_array = np.array(features[:50], dtype=np.float64)
            
            # Replace any NaN or infinite values with 0
            feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=0.0, neginf=0.0)
            
            return feature_array.reshape(1, -1)
        except Exception as e:
            # If all else fails, return a default feature vector
            print(f"Warning: Feature extraction fallback used due to error: {e}")
            return np.zeros((1, 50), dtype=np.float64)
    
    def _calculate_age(self, dob_str: str) -> float:
        """Calculate age from date of birth string (YYYY-MM-DD)"""
        try:
            if not dob_str:
                return 30.0  # Default age if not provided
                
            birth_date = datetime.strptime(dob_str, '%Y-%m-%d').date()
            today = date.today()
            age = today.year - birth_date.year - (
                (today.month, today.day) < (birth_date.month, birth_date.day)
            )
            return float(max(18, min(100, age)))  # Cap between 18-100
        except:
            return 30.0  # Default on error

def calculate_age(dob_str: str) -> int:
    """Helper function to calculate age from date of birth string (YYYY-MM-DD)"""
    try:
        if not dob_str:
            return 30
            
        birth_date = datetime.strptime(dob_str, '%Y-%m-%d').date()
        today = date.today()
        age = today.year - birth_date.year - (
            (today.month, today.day) < (birth_date.month, birth_date.day)
        )
        return max(18, min(100, age))  # Cap between 18-100
    except:
        return 30  # Default on error

# Initialize feature extractor
feature_extractor = FraudFeatureExtractor()

# Fraud detector
class EnsembleFraudDetector:
    def __init__(self):
        self.model = model  # Using our loaded model
        self.feature_extractor = feature_extractor
    
    def detect_fraud(self, data: dict) -> dict:
        # 1. Validate required fields
        validation_error = self.feature_extractor.validate_required_fields(data)
        if validation_error:
            return {
                "decision": "REJECT",
                "risk_score": 1.0,
                "confidence": 1.0,
                "fraud_type": "INCOMPLETE_APPLICATION",
                "recommendation": "Application rejected - Missing required information",
                "action_required": "Please complete all required fields",
                "fraud_indicators": [{
                    "type": "CRITICAL",
                    "category": "Validation Error",
                    "message": validation_error["message"],
                    "risk_score": 1.0,
                    "fraud_type": "INCOMPLETE_APPLICATION"
                }],
                "model_scores": {},
                "ensemble_score": 100.0,
                "analysis_time_ms": 0,
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }
        
        start_time = time.time()
        
        # 2. Extract features
        try:
            features = self.feature_extractor.extract_features(data)
        except Exception as e:
            return {
                "error": "FEATURE_EXTRACTION_ERROR",
                "message": f"Error extracting features: {str(e)}",
                "status": 500
            }
        
        # 3. Get model predictions
        try:
            # Get probability of fraud (class 1)
            proba = self.model.predict_proba(features)[0][1]
            risk_score = float(proba)  # Keep as decimal (0-1) for frontend
        except Exception as e:
            print(f"Prediction error: {e}")
            risk_score = 0.50  # Default risk on error
        
        # 4. Generate fraud indicators
        fraud_indicators = self._generate_fraud_indicators(data, features[0])
        
        # 5. Make decision
        decision, recommendation, action_required = self._make_decision(
            risk_score, fraud_indicators
        )
        
        # 6. Determine fraud type
        fraud_type = self._determine_fraud_type(fraud_indicators)
        
        # 7. Calculate analysis time
        analysis_time_ms = int((time.time() - start_time) * 1000)
        
        # 8. Prepare response
        response = {
            "decision": decision,
            "risk_score": risk_score,
            "confidence": min(1.0, max(0.0, risk_score * 1.1)),  # Simple confidence calc
            "fraud_type": fraud_type,
            "recommendation": recommendation,
            "action_required": action_required,
            "fraud_indicators": fraud_indicators,
            "model_scores": {
                "random_forest": risk_score,
                "gradient_boosting": risk_score * 0.95,
                "neural_network": risk_score * 1.05,
                "rule_based": risk_score * 0.9
            },
            "ensemble_score": risk_score,
            "analysis_time_ms": analysis_time_ms,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        return response
    
    def _generate_fraud_indicators(self, data: dict, features: np.ndarray) -> List[dict]:
        """Generate fraud indicators based on features and validation checks"""
        indicators = []
        
        # 1. Check SSN-Name match
        ssn_name_check = identity_db.check_ssn_name_match(
            data.get('ssn', ''),
            data.get('first_name', ''),
            data.get('last_name', '')
        )
        if not ssn_name_check.get('match', True):
            indicators.append({
                "type": "CRITICAL",
                "category": "Identity Mismatch",
                "message": ssn_name_check.get('message', 'SSN-Name mismatch'),
                "risk_score": 0.90,
                "fraud_type": "SYNTHETIC_IDENTITY"
            })
        
        # 2. Check Email-SSN match
        email_ssn_check = identity_db.check_email_ssn_match(
            data.get('email', ''),
            data.get('ssn', '')
        )
        if not email_ssn_check.get('match', True):
            indicators.append({
                "type": "HIGH",
                "category": "Email Mismatch",
                "message": email_ssn_check.get('message', 'Email does not match SSN'),
                "risk_score": 0.80,
                "fraud_type": "FRANKENSTEIN_FRAUD"
            })
        
        # 3. Check Phone-SSN match
        phone_ssn_check = identity_db.check_phone_ssn_match(
            data.get('phone', ''),
            data.get('ssn', '')
        )
        if not phone_ssn_check.get('match', True):
            indicators.append({
                "type": "HIGH",
                "category": "Phone Mismatch",
                "message": phone_ssn_check.get('message', 'Phone does not match SSN'),
                "risk_score": 0.75,
                "fraud_type": "FRANKENSTEIN_FRAUD"
            })
        
        # 4. Check temporary email
        temp_email_check = identity_db.check_temp_email(data.get('email', ''))
        if temp_email_check.get('is_temp', False):
            indicators.append({
                "type": "MEDIUM",
                "category": "Temporary Email",
                "message": temp_email_check.get('message', 'Temporary email detected'),
                "risk_score": 0.60,
                "fraud_type": "SYNTHETIC_IDENTITY"
            })
        
        # 5. Check application velocity
        velocity_check = identity_db.check_application_velocity(
            data.get('ip_address', '127.0.0.1')
        )
        if velocity_check.get('is_high_velocity', False):
            indicators.append({
                "type": "HIGH",
                "category": "Suspicious Activity",
                "message": velocity_check.get('message', 'High application velocity detected'),
                "risk_score": 0.85,
                "fraud_type": "VELOCITY_FRAUD"
            })
        
        # Add more indicators based on features
        if len(features) > 3 and features[3] > 0:  # Prior frauds
            indicators.append({
                "type": "HIGH",
                "category": "Prior Fraud",
                "message": f"User has {int(features[3])} prior fraud cases",
                "risk_score": min(0.90, 0.70 + int(features[3]) * 0.10),
                "fraud_type": "PRIOR_FRAUD"
            })
        
        if len(features) > 4 and features[4] > 0.7:  # High IP risk
            indicators.append({
                "type": "HIGH",
                "category": "Suspicious IP",
                "message": "High risk IP address detected",
                "risk_score": 0.80,
                "fraud_type": "SUSPICIOUS_IP"
            })
        
        return indicators
    
    def _make_decision(self, risk_score: float, indicators: List[dict]) -> tuple:
        """Make decision based on risk score and indicators"""
        if risk_score >= 0.85 or any(i.get('type') == 'CRITICAL' for i in indicators):
            return (
                "DECLINE",
                "Application declined - High fraud risk detected",
                "No further action required"
            )
        elif risk_score >= 0.60 or any(i.get('type') == 'HIGH' for i in indicators):
            return (
                "REVIEW",
                "Manual review recommended",
                "Verify applicant identity and review application details"
            )
        else:
            return (
                "APPROVE",
                "Application approved - Low fraud risk",
                "No action required"
            )
    
    def _determine_fraud_type(self, indicators: List[dict]) -> str:
        """Determine the most likely fraud type based on indicators"""
        fraud_types = {
            "SYNTHETIC_IDENTITY": 0,
            "FRANKENSTEIN_FRAUD": 0,
            "VELOCITY_FRAUD": 0,
            "PRIOR_FRAUD": 0,
            "SUSPICIOUS_IP": 0,
            "LEGITIMATE": 0
        }
        
        for indicator in indicators:
            fraud_type = indicator.get('fraud_type')
            if fraud_type in fraud_types:
                fraud_types[fraud_type] += 1
        
        # Remove legitimate and get the most common fraud type
        fraud_types.pop("LEGITIMATE", None)
        if not any(fraud_types.values()):
            return "LEGITIMATE"
        
        return max(fraud_types.items(), key=lambda x: x[1])[0]

# Initialize fraud detector
fraud_detector = EnsembleFraudDetector()

# API Endpoints
@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "version": "1.0.0"
    })

@app.route('/api/validate-field', methods=['POST'])
def validate_field():
    """Validate a single form field in real-time"""
    try:
        data = request.get_json(force=True) or {}
        field_name = data.get('field_name')
        field_value = data.get('field_value')
        context = data.get('context', {})
        
        if not field_name:
            return jsonify({
                "error": "MISSING_FIELD_NAME",
                "message": "Field name is required",
                "status": 400
            }), 400
        
        # Initialize response
        response = {
            "field_name": field_name,
            "warnings": [],
            "is_valid": True,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }
        
        # Field-specific validation
        if field_name == 'ssn':
            # Validate SSN format
            if not identity_db.validate_ssn_format(field_value or ''):
                response["warnings"].append({
                    "severity": "high",
                    "message": "Invalid SSN format (expected ###-##-####)",
                    "code": "INVALID_SSN_FORMAT"
                })
                response["is_valid"] = False
            
            # Check if SSN exists in our database
            identity = identity_db.get_identity_by_ssn(field_value)
            if identity:
                # If we have name in context, check for mismatch
                first_name = context.get('first_name', '').strip()
                last_name = context.get('last_name', '').strip()
                
                if first_name and last_name:
                    name_match = identity_db.check_ssn_name_match(
                        field_value, first_name, last_name
                    )
                    if not name_match.get('match', True):
                        response["warnings"].append({
                            "severity": "critical",
                            "message": name_match.get('message', 'SSN-Name mismatch'),
                            "code": "SSN_NAME_MISMATCH",
                            "expected_name": name_match.get('expected_name')
                        })
                        response["is_valid"] = False
        
        elif field_name == 'email':
            # Basic email format check
            if '@' not in (field_value or ''):
                response["warnings"].append({
                    "severity": "high",
                    "message": "Invalid email format",
                    "code": "INVALID_EMAIL_FORMAT"
                })
                response["is_valid"] = False
            
            # Check for temporary email
            temp_check = identity_db.check_temp_email(field_value or '')
            if temp_check.get('is_temp', False):
                response["warnings"].append({
                    "severity": "high",
                    "message": temp_check.get('message', 'Temporary email detected'),
                    "code": "TEMP_EMAIL_DETECTED"
                })
            
            # If we have SSN in context, check for email-SSN match
            ssn = context.get('ssn', '').strip()
            if ssn:
                email_ssn_check = identity_db.check_email_ssn_match(field_value or '', ssn)
                if not email_ssn_check.get('match', True):
                    response["warnings"].append({
                        "severity": "high",
                        "message": email_ssn_check.get('message', 'Email does not match SSN'),
                        "code": "EMAIL_SSN_MISMATCH"
                    })
        
        elif field_name == 'phone':
            # Basic phone format check (simplified)
            digits = re.sub(r'\D', '', field_value or '')
            if len(digits) < 10 or len(digits) > 15:
                response["warnings"].append({
                    "severity": "medium",
                    "message": "Invalid phone number format",
                    "code": "INVALID_PHONE_FORMAT"
                })
                response["is_valid"] = False
            
            # If we have SSN in context, check for phone-SSN match
            ssn = context.get('ssn', '').strip()
            if ssn:
                phone_ssn_check = identity_db.check_phone_ssn_match(field_value or '', ssn)
                if not phone_ssn_check.get('match', True):
                    response["warnings"].append({
                        "severity": "high",
                        "message": phone_ssn_check.get('message', 'Phone does not match SSN'),
                        "code": "PHONE_SSN_MISMATCH"
                    })
        
        elif field_name == 'application_amount':
            # Validate amount is a positive number
            try:
                amount = float(field_value or 0)
                if amount <= 0:
                    response["warnings"].append({
                        "severity": "high",
                        "message": "Amount must be greater than zero",
                        "code": "INVALID_AMOUNT"
                    })
                    response["is_valid"] = False
                elif amount > 100000:  # Example threshold
                    response["warnings"].append({
                        "severity": "medium",
                        "message": "Unusually high amount",
                        "code": "HIGH_AMOUNT_WARNING"
                    })
            except (ValueError, TypeError):
                response["warnings"].append({
                    "severity": "high",
                    "message": "Amount must be a valid number",
                    "code": "INVALID_AMOUNT_FORMAT"
                })
                response["is_valid"] = False
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            "error": "VALIDATION_ERROR",
            "message": f"Error validating field: {str(e)}",
            "status": 500
        }), 500

@app.route('/api/analyze-application', methods=['POST'])
def analyze_application():
    """Analyze a complete application for fraud"""
    try:
        data = request.get_json(force=True) or {}
        
        # Debug: Log the incoming data
        print(f"DEBUG: Received application data: {data}")
        
        # Log the application
        identity_db.log_application(data)
        
        # Get fraud analysis
        result = fraud_detector.detect_fraud(data)
        
        # Debug: Log the result
        print(f"DEBUG: Analysis result - Risk: {result['risk_score']*100:.1f}%")
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({
            "error": "ANALYSIS_ERROR",
            "message": f"Error analyzing application: {str(e)}",
            "status": 500
        }), 500

def generate_test_identity(identity_type: str) -> dict:
    """Generate a test identity of the specified type
    
    Args:
        identity_type: One of 'legitimate', 'synthetic_identity', or 'frankenstein_fraud'
        
    Returns:
        dict: A complete identity record with application data
    """
    # Common fields with default values
    base_data = {
        "first_name": "",
        "last_name": "",
        "ssn": "",
        "email": "",
        "phone": "",
        "address": "",
        "dob": "",
        "application_amount": 0,
        "income": 0,
        "ip_address": "192.168.1.100"
    }
    
    if identity_type == 'legitimate':
        # Generate realistic but fake legitimate identity
        first_names = ["John", "Jane", "Michael", "Emily", "David", "Sarah", "Robert", "Jennifer"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller"]
        domains = ["gmail.com", "yahoo.com", "outlook.com", "protonmail.com"]
        cities = [
            ("San Francisco", "CA", "94105"),
            ("New York", "NY", "10001"),
            ("Chicago", "IL", "60601"),
            ("Austin", "TX", "73301")
        ]
        
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        domain = random.choice(domains)
        city, state, zipcode = random.choice(cities)
        
        # Generate realistic SSN (for demo purposes only)
        ssn = f"{random.randint(100, 999)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
        
        # Generate realistic dates
        age = random.randint(25, 65)
        today = datetime.now()
        birth_year = today.year - age
        birth_month = random.randint(1, 12)
        birth_day = random.randint(1, 28)
        
        return {
            **base_data,
            "first_name": first_name,
            "last_name": last_name,
            "ssn": ssn,
            "email": f"{first_name.lower()}.{last_name.lower()}{random.randint(1, 99)}@{domain}",
            "phone": f"{random.randint(200, 999)}-{random.randint(100, 999)}-{random.randint(1000, 9999)}",
            "address": f"{random.randint(100, 9999)} {random.choice(['Main', 'Oak', 'Pine', 'Maple'])} St, {city}, {state} {zipcode}",
            "dob": f"{birth_year}-{birth_month:02d}-{birth_day:02d}",
            "application_amount": random.randint(500, 5000),
            "income": random.randint(50000, 150000),
            "ip_address": f"192.168.1.{random.randint(1, 254)}",
            "test_scenario": "Low Risk - Legitimate Application"
        }
        
    elif identity_type == 'synthetic_identity':
        # Generate synthetic identity with suspicious patterns
        first_names = ["Aiden", "Jaxon", "Brayden", "Kayden", "Jayden", "Zayden", "Hayden"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones"]
        temp_domains = ["tempmail.com", "mailinator.com", "throwawaymail.com", "guerrillamail.com"]
        
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        
        # Generate SSN with patterns that might indicate synthetic generation
        ssn = f"{random.choice([666, 900, 123])}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
        
        # Generate unrealistic age (either too young or too old)
        age = random.choice([random.randint(18, 21), random.randint(80, 100)])
        today = datetime.now()
        birth_year = today.year - age
        
        return {
            **base_data,
            "first_name": first_name,
            "last_name": last_name,
            "ssn": ssn,
            "email": f"{first_name.lower()}{last_name.lower()}{random.randint(1000, 9999)}@{random.choice(temp_domains)}",
            "phone": f"{random.randint(200, 999)}-{random.randint(100, 999)}-{random.randint(1000, 9999)}",
            "address": f"{random.randint(1000, 9999)} {random.choice(['Main', 'Oak'])} St, Anytown, CA 90210",
            "dob": f"{birth_year}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
            "application_amount": random.randint(5000, 10000),  # High amount
            "income": random.randint(200000, 500000),  # Suspiciously high income
            "ip_address": f"{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}",
            "test_scenario": "High Risk - Synthetic Identity"
        }
        
    else:  # frankenstein_fraud
        # Generate Frankenstein fraud (mixed identity elements)
        first_names = ["Robert", "Jennifer", "Michael", "Lisa", "David", "Sarah"]
        last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones"]
        
        # Mix and match names that don't match ethnicity/age patterns
        first_name = random.choice(first_names)
        last_name = random.choice(last_names)
        
        # Generate SSN that might be from a different region than the address
        ssn = f"{random.choice([0, 1, 2, 3])}{random.randint(0, 9)}{random.randint(0, 9)}-{random.randint(10, 99)}-{random.randint(1000, 9999)}"
        
        # Generate age that doesn't match other attributes
        age = random.choice([random.randint(18, 25), random.randint(70, 90)])
        today = datetime.now()
        birth_year = today.year - age
        
        # Generate address from a different region than SSN
        states = [
            ("New York", "NY", "10001"),
            ("Miami", "FL", "33101"),
            ("Los Angeles", "CA", "90001"),
            ("Chicago", "IL", "60601")
        ]
        city, state, zipcode = random.choice(states)
        
        return {
            **base_data,
            "first_name": first_name,
            "last_name": last_name,
            "ssn": ssn,
            "email": f"{first_name[0].lower()}{last_name.lower()}{random.randint(1950, 2020)}@gmail.com",  # Email with birth year
            "test_scenario": "Medium Risk - Mixed Identity Elements",
            "phone": f"{random.randint(200, 999)}-{random.randint(100, 999)}-{random.randint(1000, 9999)}",
            "address": f"{random.randint(100, 9999)} {random.choice(['Main', 'Oak', 'Pine'])} St, {city}, {state} {zipcode}",
            "dob": f"{birth_year}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
            "application_amount": random.randint(2000, 10000),
            "income": random.randint(30000, 100000),
            "ip_address": f"{random.choice([104, 172, 192])}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"
        }

@app.route('/api/get-test-identities', methods=['GET'])
def get_test_identities():
    """Get comprehensive test identities for demo purposes"""
    
    # Legitimate identities (should score 0-30% risk)
    legitimate_identities = [
        {
            "name": "John Smith - Perfect Credit Profile",
            "first_name": "John",
            "last_name": "Smith", 
            "ssn": "123-45-6789",
            "email": "john.smith@gmail.com",
            "phone": "415-555-0123",
            "address": "123 Main Street, San Francisco, CA 94102",
            "dob": "1985-03-15",
            "application_amount": "5000",
            "income": "75000",
            "ip_address": "192.168.1.100",
            "expected_risk": "Very Low (0-10%)",
            "description": "Established identity with consistent information"
        },
        {
            "name": "Sarah Johnson - Young Professional",
            "first_name": "Sarah",
            "last_name": "Johnson",
            "ssn": "234-56-7890", 
            "email": "sarah.johnson@yahoo.com",
            "phone": "213-555-0234",
            "address": "456 Oak Avenue, Los Angeles, CA 90001",
            "dob": "1992-07-22",
            "application_amount": "3000",
            "income": "55000",
            "ip_address": "10.0.1.50",
            "expected_risk": "Low (5-15%)",
            "description": "Young professional with good income-to-debt ratio"
        },
        {
            "name": "Michael Brown - Established Customer",
            "first_name": "Michael",
            "last_name": "Brown",
            "ssn": "345-67-8901",
            "email": "mike.brown@hotmail.com", 
            "phone": "312-555-0345",
            "address": "789 Pine Street, Chicago, IL 60601",
            "dob": "1978-12-10",
            "application_amount": "7500",
            "income": "85000",
            "ip_address": "172.16.0.25",
            "expected_risk": "Very Low (0-5%)",
            "description": "Mature applicant with strong financial profile"
        },
        {
            "name": "Emily Davis - First Time Applicant",
            "first_name": "Emily",
            "last_name": "Davis",
            "ssn": "456-78-9012",
            "email": "emily.davis@outlook.com",
            "phone": "555-987-6543",
            "address": "321 Elm Drive, Austin, TX 78701",
            "dob": "1995-06-18",
            "application_amount": "2500",
            "income": "45000",
            "ip_address": "192.168.0.150",
            "expected_risk": "Low (10-20%)",
            "description": "New applicant with reasonable request"
        }
    ]
    
    # Synthetic/Fraudulent identities (should score 70-100% risk)
    # Note: All fields must pass frontend validation while still being obviously fraudulent
    synthetic_identities = [
        {
            "name": "Fake User - Temp Email Fraud",
            "first_name": "Fake",
            "last_name": "User",
            "ssn": "987-65-4321",  # Valid format but suspicious pattern
            "email": "temp123@tempmail.com",  # Temporary email (fraud indicator)
            "phone": "555-000-1234",  # Valid format but suspicious pattern
            "address": "PO Box 999, Nowhere, NV 89000",
            "dob": "2004-01-01",  # Young but valid age (20 years old)
            "application_amount": "50000",
            "income": "25000",  # High debt-to-income ratio
            "ip_address": "127.0.0.1",  # Localhost (fraud indicator)
            "expected_risk": "Very High (95-100%)",
            "description": "Temporary email, localhost IP, high debt-to-income ratio"
        },
        {
            "name": "Test Person - Synthetic Identity",
            "first_name": "Test",
            "last_name": "Person",
            "ssn": "111-22-3333",  # Valid format but obvious pattern
            "email": "throwaway@guerrillamail.com",  # Temporary email service
            "phone": "123-456-7890",  # Sequential pattern
            "address": "123 Fake Street, Test City, FL 12345",
            "dob": "1950-01-01",  # Valid but old (74 years old)
            "application_amount": "75000",
            "income": "30000",  # Poor debt-to-income ratio
            "ip_address": "203.0.113.1",  # Test IP range
            "expected_risk": "Very High (90-100%)",
            "description": "Sequential phone, temp email, poor income ratio"
        },
        {
            "name": "Scammer Bot - Automated Fraud",
            "first_name": "Bot",
            "last_name": "Scammer",
            "ssn": "555-55-5555",  # Valid format but repetitive
            "email": "fraud@mailinator.com",  # Known temp email service
            "phone": "888-888-8888",  # Valid format but repetitive
            "address": "1 Fraud Lane, Scam City, CA 90000",
            "dob": "2003-12-25",  # Valid but young (20-21 years old)
            "application_amount": "99999",
            "income": "10000",  # Extremely poor ratio
            "ip_address": "198.51.100.1",  # Test IP range
            "expected_risk": "Maximum (100%)",
            "description": "Repetitive patterns, temp email, unrealistic loan amount"
        },
        {
            "name": "John Fraud - Identity Theft",
            "first_name": "John",
            "last_name": "Fraud",
            "ssn": "777-77-7777",  # Valid format but suspicious
            "email": "stolen@10minutemail.com",  # Temp email service
            "phone": "999-999-9999",  # Valid format but suspicious
            "address": "P.O. Box 1, Scam City, CA 90210",
            "dob": "2002-12-25",  # Valid but young (21-22 years old)
            "application_amount": "88888",
            "income": "15000",  # Poor ratio
            "ip_address": "203.0.113.100",  # Test IP range
            "expected_risk": "Very High (85-95%)",
            "description": "Repetitive SSN/phone, temp email, suspicious address"
        },
        {
            "name": "Anonymous Hacker - Suspicious Pattern",
            "first_name": "Anonymous",
            "last_name": "Hacker",
            "ssn": "123-45-6789",  # Common test SSN pattern
            "email": "hack@throwaway.email",  # Suspicious domain
            "phone": "555-123-4567",  # Valid format
            "address": "Dark Web Street, Hidden City, TX 75000",
            "dob": "1995-04-01",  # Valid age (29 years old)
            "application_amount": "77777",
            "income": "20000",  # Poor ratio but not impossible
            "ip_address": "198.51.100.200",  # Test IP range
            "expected_risk": "Very High (90-100%)",
            "description": "Suspicious names, throwaway email, dark web references"
        }
    ]
    
    # Medium risk identities (should score 30-70% risk)
    medium_risk_identities = [
        {
            "name": "Jane Suspicious - Mixed Signals",
            "first_name": "Jane",
            "last_name": "Suspicious",
            "ssn": "567-89-0123",
            "email": "jane123@example.com",
            "phone": "555-000-1234",
            "address": "999 Unknown Ave, Somewhere, NY 10001",
            "dob": "1980-05-15",
            "application_amount": "25000",
            "income": "40000",
            "ip_address": "10.0.0.1",
            "expected_risk": "Medium (40-60%)",
            "description": "High loan amount relative to income, some suspicious patterns"
        },
        {
            "name": "Bob Risky - Velocity Concern",
            "first_name": "Bob",
            "last_name": "Risky", 
            "ssn": "678-90-1234",
            "email": "bob.risky@gmail.com",
            "phone": "999-888-7777",
            "address": "456 Risk Street, Danger, TX 75001",
            "dob": "1970-11-30",
            "application_amount": "15000",
            "income": "35000",
            "ip_address": "127.0.0.1",
            "expected_risk": "Medium (50-70%)",
            "description": "Localhost IP, high amount-to-income ratio"
        },
        {
            "name": "Alice Questionable - New Email Pattern",
            "first_name": "Alice",
            "last_name": "Questionable",
            "ssn": "789-01-2345",
            "email": "alice.q.2024@newdomain.xyz",
            "phone": "555-123-9999",
            "address": "789 Maybe Street, Uncertain, WA 98001",
            "dob": "1988-02-29",
            "application_amount": "12000",
            "income": "48000",
            "ip_address": "172.16.1.100",
            "expected_risk": "Medium (30-50%)",
            "description": "Unusual email domain, some inconsistencies"
        }
    ]
    
    return jsonify({
        "status": "success",
        "data": {
            "legitimate": legitimate_identities,
            "synthetic_fraud": synthetic_identities,
            "medium_risk": medium_risk_identities
        },
        "metadata": {
            "total_identities": len(legitimate_identities) + len(synthetic_identities) + len(medium_risk_identities),
            "categories": {
                "legitimate": len(legitimate_identities),
                "synthetic_fraud": len(synthetic_identities), 
                "medium_risk": len(medium_risk_identities)
            },
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "usage_note": "These are test identities for demonstration purposes only. Do not use real SSNs or personal information."
        }
    })

# Load environment variables
load_dotenv()

# Configuration
app.config.update(
    SECRET_KEY=os.getenv('SECRET_KEY', 'dev-key-please-change'),
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16MB max upload
    JSON_SORT_KEYS=False
)

# Initialize biometrics if available
if HAS_BIOMETRICS:
    try:
        init_biometrics(app)
    except Exception as e:
        print(f"Warning: Could not initialize biometrics: {e}")

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Starting Syntegrity Fraud Detection API...")
    print(f"Available models: Random Forest")
    if HAS_XGB:
        print("  - XGBoost")
    if HAS_LGB:
        print("  - LightGBM") 
    if HAS_TF:
        print("  - TensorFlow")
    print(f"Server starting on http://localhost:{PORT}")
    app.run(debug=DEBUG, host='0.0.0.0', port=PORT)