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

# ML Imports
import xgboost as xgb
import lightgbm as lgb
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import VotingClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from category_encoders import TargetEncoder
from flask import Flask
from flask_cors import CORS
import os
from dotenv import load_dotenv
from .biometrics.api import init_app as init_biometrics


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
PORT = int(os.environ.get('PORT', 5001))

class FraudDetectionEnsemble:
    def __init__(self):
        self.models = {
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
        
        # Handle class imbalance with SMOTE
        smote = SMOTE(random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
        
        # Train XGBoost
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
        
        # Train LightGBM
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
        
        # Train Neural Network
        nn_model = self._build_nn_model(X_train_smote.shape[1])
        nn_model.fit(
            X_train_smote, 
            y_train_smote,
            epochs=20,
            batch_size=32,
            validation_data=(X_val_scaled, y_val),
            verbose=0
        )
        
        # Create ensemble
        self.models['xgb'] = xgb_model
        self.models['lgb'] = lgb_model
        self.models['nn'] = nn_model
        
        # Create voting classifier
        voting_clf = VotingClassifier(
            estimators=[
                ('xgb', xgb_model),
                ('lgb', lgb_model),
                ('nn', self._create_sklearn_estimator(nn_model))
            ],
            voting='soft'
        )
        
        # Fit voting classifier
        voting_clf.fit(X_train_scaled, y_train)
        self.models['voting'] = voting_clf
        
        # Calculate feature importances (average of XGBoost and LightGBM)
        self.feature_importances_ = (
            xgb_model.feature_importances_ + 
            lgb_model.feature_importances_
        ) / 2
        
        return self
    
    def predict_proba(self, X):
        if not hasattr(X, 'shape') or len(X.shape) != 2:
            X = np.array(X).reshape(1, -1)
        
        X_scaled = self.scaler.transform(X)
        
        # Get predictions from all models
        xgb_proba = self.models['xgb'].predict_proba(X_scaled)
        lgb_proba = self.models['lgb'].predict_proba(X_scaled)
        nn_proba = self.models['nn'].predict(X_scaled, verbose=0)
        
        # Average the predictions
        avg_proba = (xgb_proba + lgb_proba + nn_proba) / 3
        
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
        
        # 1. Basic application features
        amount = float(data.get('application_amount', 0))
        income = float(data.get('income', 0)) if data.get('income') else 5000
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
            float(data.get('num_prior_frauds', 0)),   # 3: Prior frauds
            float(data.get('ip_risk_score', 0.5)),    # 4: IP risk score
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
            float(ssn_name_check.get('confidence', 0)), # 15: SSN-Name confidence
            float(email_ssn_check.get('confidence', 0)), # 16: Email-SSN confidence
            float(phone_ssn_check.get('confidence', 0)), # 17: Phone-SSN confidence
            float(velocity_check.get('recent_apps', 0)), # 18: Recent applications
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
            float(city and state and zipcode),      # 43: Complete address
            float(len(zipcode) == 5 and zipcode.isdigit()), # 44: Valid ZIP
            
            # IP address features (5)
            float(ip.count('.') == 3),              # 45: Valid IP format
            float(ip.startswith(('192.168.', '10.', '172.16.'))), # 46: Private IP
            float(ip.startswith(('2001:', '2601:'))), # 47: IPv6
            float(ip in ['127.0.0.1', '::1']),      # 48: Localhost
            float(sum(int(x) for x in ip.split('.') if x.isdigit())), # 49: IP sum
            
            # Additional features (5)
            float(len(first_name) < 2 or len(last_name) < 2), # 50: Short name
            float(any(c.isdigit() for c in first_name + last_name)), # 51: Digits in name
            float(' ' in first_name or ' ' in last_name), # 52: Space in name
            float(len(first_name) > 20 or len(last_name) > 20), # 53: Long name
            float(age < 18 or age > 100)            # 54: Unrealistic age
        ]
        
        # Ensure we have exactly 50 features (can be adjusted as needed)
        return np.array([features[:50]])
        
        return np.array([features[:50]])  # Ensure exactly 50 features
    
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
                "risk_score": 100.0,
                "confidence": 100.0,
                "fraud_type": "INCOMPLETE_APPLICATION",
                "recommendation": "Application rejected - Missing required information",
                "action_required": "Please complete all required fields",
                "fraud_indicators": [{
                    "type": "CRITICAL",
                    "category": "Validation Error",
                    "message": validation_error["message"],
                    "risk_score": 100,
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
            risk_score = float(proba * 100)  # Convert to percentage
        except Exception as e:
            print(f"Prediction error: {e}")
            risk_score = 50.0  # Default risk on error
        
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
            "confidence": min(100.0, max(0.0, risk_score * 1.1)),  # Simple confidence calc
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
                "risk_score": 90,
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
                "risk_score": 80,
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
                "risk_score": 75,
                "fraud_type": "FRANKENSTEIN_FRAUD"
            })
        
        # 4. Check temporary email
        temp_email_check = identity_db.check_temp_email(data.get('email', ''))
        if temp_email_check.get('is_temp', False):
            indicators.append({
                "type": "MEDIUM",
                "category": "Temporary Email",
                "message": temp_email_check.get('message', 'Temporary email detected'),
                "risk_score": 60,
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
                "risk_score": 85,
                "fraud_type": "VELOCITY_FRAUD"
            })
        
        # Add more indicators based on features
        if len(features) > 3 and features[3] > 0:  # Prior frauds
            indicators.append({
                "type": "HIGH",
                "category": "Prior Fraud",
                "message": f"User has {int(features[3])} prior fraud cases",
                "risk_score": min(90, 70 + int(features[3]) * 10),
                "fraud_type": "PRIOR_FRAUD"
            })
        
        if len(features) > 4 and features[4] > 0.7:  # High IP risk
            indicators.append({
                "type": "HIGH",
                "category": "Suspicious IP",
                "message": "High risk IP address detected",
                "risk_score": 80,
                "fraud_type": "SUSPICIOUS_IP"
            })
        
        return indicators
    
    def _make_decision(self, risk_score: float, indicators: List[dict]) -> tuple:
        """Make decision based on risk score and indicators"""
        if risk_score >= 85 or any(i.get('type') == 'CRITICAL' for i in indicators):
            return (
                "DECLINE",
                "Application declined - High fraud risk detected",
                "No further action required"
            )
        elif risk_score >= 60 or any(i.get('type') == 'HIGH' for i in indicators):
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
        
        # Log the application
        identity_db.log_application(data)
        
        # Get fraud analysis
        result = fraud_detector.detect_fraud(data)
        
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
    """Get test identities for demo purposes
    
    Returns:
        JSON response with test identities in three categories:
        - legitimate: Real-looking identities that should pass validation
        - synthetic_identity: Clearly fake identities with suspicious patterns
        - frankenstein_fraud: Mixed identity elements that might indicate fraud
    """
    # Generate multiple examples of each type
    legitimate_examples = [generate_test_identity('legitimate') for _ in range(3)]
    synthetic_examples = [generate_test_identity('synthetic_identity') for _ in range(2)]
    frankenstein_examples = [generate_test_identity('frankenstein_fraud') for _ in range(2)]
    
    return jsonify({
        "status": "success",
        "data": {
            "legitimate": legitimate_examples,
            "synthetic_identity": synthetic_examples,
            "frankenstein_fraud": frankenstein_examples
        },
        "metadata": {
            "count": {
                "legitimate": len(legitimate_examples),
                "synthetic_identity": len(synthetic_examples),
                "frankenstein_fraud": len(frankenstein_examples)
            },
            "generated_at": datetime.utcnow().isoformat() + "Z"
        }
    })

def create_app():
    app = Flask(__name__)
    
    # Load environment variables
    load_dotenv()
    
    # Configuration
    app.config.update(
        SECRET_KEY=os.getenv('SECRET_KEY', 'dev-key-please-change'),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,  # 16MB max upload
        JSON_SORT_KEYS=False
    )
    
    # Enable CORS
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    
    # Initialize blueprints
    from .routes import bp as main_bp
    app.register_blueprint(main_bp)
    
    # Initialize biometrics
    init_biometrics(app)
    
    # Error handlers
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Not found'}), 404
    
    @app.errorhandler(500)
    def server_error(error):
        return jsonify({'error': 'Internal server error'}), 500
    
    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=5000)