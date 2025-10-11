# backend/biometrics/models.py
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from .risk_assessment import RiskAssessor

class FraudDetectionModel:
    def __init__(self, model_type='xgb', model_path=None):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.risk_assessor = RiskAssessor()
        self.model_path = model_path or 'data/models/fraud_detection_model.joblib'
        self.load_model()
    
    def load_model(self):
        """Load a pre-trained model if it exists."""
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                return True
            except Exception as e:
                print(f"Error loading model: {e}")
        return False
    
    def save_model(self):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
    
    def prepare_features(self, session_data, device_data=None):
        """Prepare features from session and device data."""
        features = {}
        
        # Session-based features
        events = session_data.get('events', [])
        timestamps = [e.get('timestamp') for e in events if 'timestamp' in e]
        
        # Time-based features
        if len(timestamps) > 1:
            timestamps = sorted([pd.to_datetime(ts) for ts in timestamps])
            time_diffs = [(timestamps[i] - timestamps[i-1]).total_seconds() 
                         for i in range(1, len(timestamps))]
            features['avg_time_between_actions'] = np.mean(time_diffs) if time_diffs else 0
            features['std_time_between_actions'] = np.std(time_diffs) if len(time_diffs) > 1 else 0
        else:
            features['avg_time_between_actions'] = 0
            features['std_time_between_actions'] = 0
        
        # Event type counts
        event_types = [e.get('type') for e in events]
        for event_type in set(event_types):
            features[f'count_{event_type}'] = event_types.count(event_type)
        
        # Mouse movement features
        move_events = [e for e in events if e.get('type') == 'mousemove']
        if move_events:
            speeds = []
            angles = []
            prev_event = move_events[0]
            
            for event in move_events[1:]:
                dx = event.get('x', 0) - prev_event.get('x', 0)
                dy = event.get('y', 0) - prev_event.get('y', 0)
                dt = (pd.to_datetime(event['timestamp']) - 
                     pd.to_datetime(prev_event['timestamp'])).total_seconds()
                
                if dt > 0:
                    speed = (dx**2 + dy**2)**0.5 / dt
                    speeds.append(speed)
                    if len(speeds) > 1:
                        angle = np.arctan2(dy, dx)
                        angles.append(angle)
                prev_event = event
            
            features['avg_mouse_speed'] = np.mean(speeds) if speeds else 0
            features['std_mouse_speed'] = np.std(speeds) if len(speeds) > 1 else 0
            features['avg_mouse_angle'] = np.mean(angles) if angles else 0
            features['std_mouse_angle'] = np.std(angles) if angles else 0
        
        # Device features
        if device_data:
            features['is_headless'] = float(device_data.get('browser', {}).get('is_headless', False))
            features['is_vpn'] = float(device_data.get('network', {}).get('is_vpn', False))
            features['is_tor'] = float(device_data.get('network', {}).get('is_tor', False))
            features['screen_width'] = device_data.get('screen', {}).get('width', 0)
            features['screen_height'] = device_data.get('screen', {}).get('height', 0)
        
        # Risk assessment features
        risk_score, risk_factors = self.risk_assessor.assess_behavioral_risk(session_data)
        features['behavioral_risk_score'] = risk_score
        features['num_risk_factors'] = len(risk_factors)
        
        # Ensure consistent feature order
        if self.feature_columns is None:
            self.feature_columns = sorted(features.keys())
        
        # Return features in consistent order
        return np.array([[features.get(col, 0) for col in self.feature_columns]])
    
    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the fraud detection model."""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Handle class imbalance with SMOTE
        smote = SMOTE(random_state=random_state)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
        
        # Initialize and train the model
        if self.model_type == 'xgb':
            self.model = XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                scale_pos_weight=sum(y==0)/sum(y==1)  # Handle class imbalance
            )
        elif self.model_type == 'isolation':
            self.model = IsolationForest(
                n_estimators=100,
                contamination=0.1,
                random_state=random_state
            )
        else:  # Default to Random Forest
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=random_state,
                class_weight='balanced'
            )
        
        # Train the model
        self.model.fit(X_train_resampled, y_train_resampled)
        
        # Evaluate on test set
        if self.model_type == 'isolation':
            y_pred = (self.model.predict(X_test_scaled) == -1).astype(int)
        else:
            y_pred = self.model.predict(X_test_scaled)
        
        # Save the model
        self.save_model()
        
        return classification_report(y_test, y_pred)
    
    def predict(self, session_data, device_data=None):
        """Predict if the session is fraudulent."""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Prepare features
        X = self.prepare_features(session_data, device_data)
        
        # Make prediction
        if self.model_type == 'isolation':
            prediction = (self.model.predict(X) == -1).astype(int)[0]
        else:
            prediction = self.model.predict(X)[0]
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(X)[0][1]
                return prediction, float(proba)
        
        return prediction, float(prediction)
    
    def update_model(self, X, y):
        """Update the model with new data."""
        if self.model is None:
            return self.train(X, y)
        
        # Partial fit if supported
        if hasattr(self.model, 'partial_fit'):
            X_scaled = self.scaler.transform(X)
            self.model.partial_fit(X_scaled, y)
            self.save_model()
            return "Model updated with partial fit"
        
        # Otherwise retrain from scratch
        return self.train(X, y)