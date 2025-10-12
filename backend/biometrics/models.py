# backend/biometrics/models.py
import os
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import (LSTM, Dense, Dropout, BatchNormalization, 
                                   Input, MultiHeadAttention, LayerNormalization, 
                                   Flatten, Conv1D, MaxPooling1D, GlobalAveragePooling1D)
from .risk_assessment import RiskAssessor
from .lstm_model import LSTMFraudDetector
from .x_lstm import X_LSTM_Model
from .ensemble import FraudEnsemble
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
from .risk_assessment import RiskAssessor

class FraudDetectionModel:
    # Model selection configuration based on transaction type
    MODEL_SELECTION = {
        # High-value transactions (>$10,000)
        'high_value': {
            'model_type': 'xlstm',  # Highest accuracy for high-stakes decisions
            'threshold': 0.95,      # Higher confidence threshold
            'fallback': 'ensemble'  # Fallback model if confidence is low
        },
        # E-commerce transactions
        'ecommerce': {
            'model_type': 'cnn',    # Good for pattern recognition in clickstream
            'threshold': 0.85,
            'fallback': 'ensemble'
        },
        # Cryptocurrency transactions
        'crypto': {
            'model_type': 'transformer',  # Good for sequence analysis
            'threshold': 0.9,
            'fallback': 'ensemble'
        },
        # Banking/ACH transfers
        'bank_transfer': {
            'model_type': 'ensemble',  # Balanced approach
            'threshold': 0.88,
            'fallback': 'xgboost'
        },
        # Default for unknown types
        'default': {
            'model_type': 'ensemble',
            'threshold': 0.85,
            'fallback': 'xgboost'
        }
    }
    
    def __init__(self, model_type='auto', model_path=None):
        self.model_type = model_type
        self.current_tx_type = None
        self.models = {}  # Cache for loaded models
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.risk_assessor = RiskAssessor()
        
        # If specific model type is provided, use it directly
        if model_type != 'auto':
            self._init_specific_model(model_type)
        else:  # Default to loading existing model
            self.load_model()
        if model_type == 'lstm':
            self.model = LSTMFraudDetector()
        elif model_type == 'xlstm':
            self.model = X_LSTM_Model()
        elif model_type == 'cnn':
            self.model = self._build_cnn_model()
        elif model_type == 'transformer':
            self.model = self._build_transformer_model()
        elif model_type == 'qgnn':
            self.model = self._build_quantum_gnn()
        elif model_type == 'ensemble':
            self.model = FraudEnsemble()
    
    def _get_model_for_transaction(self, transaction_data):
        """Determine the appropriate model based on transaction type and amount."""
        # Extract transaction type and amount
        tx_type = transaction_data.get('type', 'default')
        amount = float(transaction_data.get('amount', 0))
        
        # Special case for high-value transactions
        if amount > 10000:  # $10,000 threshold
            tx_type = 'high_value'
        
        # Get model config for this transaction type
        model_config = self.MODEL_SELECTION.get(tx_type, self.MODEL_SELECTION['default'])
        model_type = model_config['model_type']
        
        # Cache the current transaction type and model config
        self.current_tx_type = tx_type
        self.current_model_config = model_config
        
        # Return cached model or load a new one
        if model_type not in self.models:
            self._init_specific_model(model_type)
            self.models[model_type] = self.model
        else:
            self.model = self.models[model_type]
            
        return self.model, model_config
    
    def predict(self, transaction_data, session_data=None, device_data=None):
        """
        Make a prediction for a transaction with automatic model selection.
        
        Args:
            transaction_data: Dictionary containing transaction details
            session_data: Optional session data for behavioral analysis
            device_data: Optional device fingerprinting data
            
        Returns:
            Dictionary containing prediction, confidence, and model info
        """
        # If using auto model selection, determine the best model
        if self.model_type == 'auto':
            model, model_config = self._get_model_for_transaction(transaction_data)
            model_name = f"{self.current_tx_type}_{model_config['model_type']}"
            threshold = model_config['threshold']
        else:
            model = self.model
            model_name = self.model_type
            threshold = 0.85  # Default threshold
        
        # Prepare features
        features = self.prepare_features(session_data or {}, device_data or {})
        
        # Make prediction
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            prediction = int(proba[1] >= threshold)
            confidence = float(proba[1])
        elif hasattr(model, 'predict'):
            # For Keras models
            proba = model.predict(features, verbose=0)[0][0]
            prediction = int(proba >= threshold)
            confidence = float(proba)
        else:
            raise ValueError("Model does not support prediction")
        
        # Check if we need to use fallback model (low confidence)
        if (self.model_type == 'auto' and 
            confidence < threshold and 
            'fallback' in model_config):
            fallback_model_type = model_config['fallback']
            if fallback_model_type not in self.models:
                self._init_specific_model(fallback_model_type)
                self.models[fallback_model_type] = self.model
            
            # Get fallback prediction
            fallback_model = self.models[fallback_model_type]
            if hasattr(fallback_model, 'predict_proba'):
                fallback_proba = fallback_model.predict_proba(features)[0]
                fallback_conf = float(fallback_proba[1])
                fallback_pred = int(fallback_proba[1] >= threshold)
            else:
                fallback_conf = float(fallback_model.predict(features, verbose=0)[0][0])
                fallback_pred = int(fallback_conf >= threshold)
            
            # Use fallback if it has higher confidence
            if fallback_conf > confidence:
                return {
                    'prediction': fallback_pred,
                    'confidence': fallback_conf,
                    'model_used': f"fallback_{fallback_model_type}",
                    'original_confidence': confidence,
                    'original_model': model_name,
                    'transaction_type': self.current_tx_type,
                    'threshold': threshold
                }
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'model_used': model_name,
            'transaction_type': self.current_tx_type,
            'threshold': threshold
        }

    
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
    
    def _build_cnn_model(self, input_shape=(100, 1), num_classes=2):
        """Build a CNN model for sequence classification."""
        model = Sequential([
            Conv1D(64, 3, activation='relu', padding='same', input_shape=input_shape),
            BatchNormalization(),
            MaxPooling1D(2),
            Conv1D(128, 3, activation='relu', padding='same'),
            BatchNormalization(),
            MaxPooling1D(2),
            Conv1D(256, 3, activation='relu', padding='same'),
            BatchNormalization(),
            GlobalAveragePooling1D(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam',
                     loss='sparse_categorical_crossentropy',
                     metrics=['accuracy'])
        return model

    def _build_transformer_model(self, input_shape=(100, 64), num_heads=4, ff_dim=64, num_transformer_blocks=4, mlp_units=[128], dropout=0.1, mlp_dropout=0.1):
        """Build a Transformer-based model for sequence classification."""
        inputs = Input(shape=input_shape)
        x = inputs
        
        # Create multiple transformer blocks
        for _ in range(num_transformer_blocks):
            # Self-attention
            attention_output = MultiHeadAttention(
                num_heads=num_heads, key_dim=input_shape[1] // num_heads
            )(x, x)
            x = LayerNormalization(epsilon=1e-6)(x + attention_output)
            
            # Feed-forward network
            ffn = Sequential([
                Dense(ff_dim, activation='relu'),
                Dense(input_shape[1]),
            ])
            ffn_output = ffn(x)
            x = LayerNormalization(epsilon=1e-6)(x + ffn_output)
            x = Dropout(dropout)(x)
        
        # Final MLP
        x = Flatten()(x)
        for dim in mlp_units:
            x = Dense(dim, activation='relu')(x)
            x = Dropout(mlp_dropout)(x)
            
        outputs = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer='adam',
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        return model

    def _build_quantum_gnn(self):
        """Build a hybrid Quantum-Classical Graph Neural Network."""
        # This is a placeholder for the actual implementation
        # In a real implementation, you would use a quantum computing framework like Cirq or Qiskit
        # and integrate it with TensorFlow Quantum or PennyLane
        model = Sequential([
            Dense(64, activation='relu', input_shape=(None,)),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam',
                    loss='binary_crossentropy',
                    metrics=['accuracy'])
        return model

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
            features['session_duration'] = (timestamps[-1] - timestamps[0]).total_seconds()
        else:
            features['avg_time_between_actions'] = 0
            features['std_time_between_actions'] = 0
            features['session_duration'] = 0
        
        # Event type counts and sequences
        event_types = [e.get('type') for e in events]
        event_sequence = ','.join(event_types)
        for event_type in set(event_types):
            features[f'count_{event_type}'] = event_types.count(event_type)
        
        # Mouse movement features
        move_events = [e for e in events if e.get('type') == 'mousemove']
        click_events = [e for e in events if e.get('type') == 'click']
        scroll_events = [e for e in events if e.get('type') == 'scroll']
        
        # Mouse dynamics
        if move_events:
            speeds = []
            accelerations = []
            angles = []
            prev_event = move_events[0]
            
            for i, event in enumerate(move_events[1:], 1):
                dx = event.get('x', 0) - prev_event.get('x', 0)
                dy = event.get('y', 0) - prev_event.get('y', 0)
                dt = (pd.to_datetime(event['timestamp']) - 
                     pd.to_datetime(prev_event['timestamp'])).total_seconds()
                
                if dt > 0:
                    # Calculate speed (pixels/second)
                    distance = (dx**2 + dy**2)**0.5
                    speed = distance / dt
                    speeds.append(speed)
                    
                    # Calculate acceleration
                    if i > 1 and len(speeds) > 1:
                        accel = (speeds[-1] - speeds[-2]) / dt
                        accelerations.append(accel)
                    
                    # Calculate angle
                    if distance > 0:  # Only calculate angle if there was movement
                        angle = np.arctan2(dy, dx)
                        angles.append(angle)
                
                prev_event = event
            
            # Basic statistics
            features['avg_mouse_speed'] = np.mean(speeds) if speeds else 0
            features['std_mouse_speed'] = np.std(speeds) if len(speeds) > 1 else 0
            features['max_mouse_speed'] = max(speeds) if speeds else 0
            features['avg_mouse_accel'] = np.mean(accelerations) if accelerations else 0
            features['std_mouse_accel'] = np.std(accelerations) if len(accelerations) > 1 else 0
            features['avg_mouse_angle'] = np.mean(angles) if angles else 0
            features['std_mouse_angle'] = np.std(angles) if angles else 0
            
            # Movement patterns
            features['total_mouse_distance'] = sum(
                ((move_events[i]['x'] - move_events[i-1]['x'])**2 + 
                 (move_events[i]['y'] - move_events[i-1]['y'])**2)**0.5
                for i in range(1, len(move_events))
            ) if len(move_events) > 1 else 0
        
        # Click patterns
        if click_events:
            click_intervals = [
                (pd.to_datetime(click_events[i]['timestamp']) - 
                 pd.to_datetime(click_events[i-1]['timestamp'])).total_seconds()
                for i in range(1, len(click_events))
            ]
            features['avg_click_interval'] = np.mean(click_intervals) if click_intervals else 0
            features['click_frequency'] = len(click_events) / features['session_duration'] if features['session_duration'] > 0 else 0
        
        # Scroll patterns
        if scroll_events:
            scroll_speeds = [
                e.get('deltaY', 0) / (pd.to_datetime(e['timestamp']) - 
                                     pd.to_datetime(scroll_events[max(0, i-1)]['timestamp'])).total_seconds()
                for i, e in enumerate(scroll_events)
                if i > 0 and 'deltaY' in e and 'timestamp' in e and 'timestamp' in scroll_events[i-1]
            ]
            features['avg_scroll_speed'] = np.mean(scroll_speeds) if scroll_speeds else 0
        
        # Device features
        if device_data:
            # Browser features
            browser = device_data.get('browser', {})
            features['is_headless'] = float(browser.get('is_headless', False))
            features['browser_platform'] = hash(browser.get('platform', '')) % 1000  # Simple hash for categorical
            
            # Network features
            network = device_data.get('network', {})
            features['is_vpn'] = float(network.get('is_vpn', False))
            features['is_tor'] = float(network.get('is_tor', False))
            features['connection_type'] = hash(network.get('connectionType', '')) % 1000
            
            # Screen features
            screen = device_data.get('screen', {})
            features['screen_width'] = screen.get('width', 0)
            features['screen_height'] = screen.get('height', 0)
            features['color_depth'] = screen.get('colorDepth', 0)
            features['pixel_ratio'] = screen.get('pixelRatio', 1.0)
            
            # Timezone and locale
            features['timezone_offset'] = device_data.get('timezoneOffset', 0)
            features['locale'] = hash(device_data.get('locale', '')) % 1000
        
        # Behavioral biometrics
        features['typing_speed'] = session_data.get('typingMetrics', {}).get('avg_typing_speed', 0)
        features['typing_variability'] = session_data.get('typingMetrics', {}).get('typing_variability', 0)
        
        # Risk assessment features
        risk_score, risk_factors = self.risk_assessor.assess_behavioral_risk(session_data)
        features['behavioral_risk_score'] = risk_score
        features['num_risk_factors'] = len(risk_factors)
        
        # Add risk factors as individual features
        for i, factor in enumerate(risk_factors[:10]):  # Limit to first 10 factors
            features[f'risk_factor_{i}'] = hash(factor) % 1000
        
        # Ensure consistent feature order
        if self.feature_columns is None:
            self.feature_columns = sorted(features.keys())
        
        # Convert to numpy array with consistent feature order
        feature_array = np.array([[features.get(col, 0) for col in self.feature_columns]])
        
        # For sequence models, reshape the data appropriately
        if self.model_type in ['lstm', 'xlstm', 'cnn', 'transformer']:
            # Pad or truncate sequence to fixed length (100 time steps)
            seq_length = 100
            if feature_array.shape[1] < seq_length:
                padding = np.zeros((1, seq_length - feature_array.shape[1]))
                feature_array = np.hstack([feature_array, padding])
            else:
                feature_array = feature_array[:, :seq_length]
            
            # Reshape for different model types
            if self.model_type in ['lstm', 'xlstm']:
                return feature_array.reshape(1, seq_length, 1)
            elif self.model_type == 'cnn':
                return feature_array.reshape(1, seq_length, 1)
            elif self.model_type == 'transformer':
                # Add positional encoding dimension
                return feature_array.reshape(1, seq_length, 1)
        
        return feature_array
    
def train(self, X, y, test_size=0.2, random_state=42):
    """Train the fraud detection model."""
    if self.model_type in ['lstm', 'xlstm']:
        # For LSTM models, we need to reshape the data
        X_reshaped = self._prepare_sequence_data(X)
        return self.model.train(X_reshaped, y)
    
    # For ensemble and other models, use the existing logic
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale features for non-LSTM models
    X_train_scaled = self.scaler.fit_transform(X_train)
    X_test_scaled = self.scaler.transform(X_test)
    
    # Handle class imbalance with SMOTE for non-LSTM models
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    
    # Train the model
    if self.model_type == 'ensemble':
        self.model.fit(X_train_resampled, y_train_resampled)
    else:
        self.model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate on test set
    y_pred = self.model.predict(X_test_scaled)
    if hasattr(self.model, 'predict_proba'):
        y_proba = self.model.predict_proba(X_test_scaled)[:, 1]
    
    # Save the model
    self.save_model()
    
    return classification_report(y_test, y_pred)

def _prepare_sequence_data(self, X, sequence_length=10):
    """Convert tabular data to sequences for LSTM models."""
    # This is a simplified example - you'll need to adapt this to your data
    num_samples = len(X) - sequence_length + 1
    sequences = np.array([X[i:i + sequence_length] for i in range(num_samples)])
    return sequences
    
def predict(self, session_data, device_data=None):
    """Predict if the session is fraudulent."""
    if self.model is None:
        raise ValueError("Model not trained or loaded")
    
    # Prepare features
    X = self.prepare_features(session_data, device_data)
    
    # Make prediction based on model type
    if self.model_type in ['lstm', 'xlstm']:
        X_reshaped = self._prepare_sequence_data(X)
        prediction = self.model.predict(X_reshaped)
        return int(prediction[0][0] > 0.5), float(prediction[0][0])
    else:
        if self.model_type != 'ensemble':
            X = self.scaler.transform(X)
        
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0][1]
            prediction = int(proba > 0.5)
            return prediction, float(proba)
        
        prediction = self.model.predict(X)[0]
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

    def save_model(self):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        
        if self.model_type in ['lstm', 'xlstm']:
            # Save TensorFlow models using their native format
            model_path = self.model_path.replace('.joblib', '.h5')
            self.model.save_weights(model_path)
        else:
            # Save scikit-learn models with joblib
            joblib.dump({
                'model': self.model,
            'feature_columns': self.feature_columns,
            'model_type': self.model_type
        }, self.model_path)

def load_model(self):
    """Load a pre-trained model if it exists."""
    if os.path.exists(self.model_path):
        try:
            if self.model_type in ['lstm', 'xlstm']:
                model_path = self.model_path.replace('.joblib', '.h5')
                self.model.load_weights(model_path)
            else:
                saved = joblib.load(self.model_path)
                self.model = saved['model']
                self.feature_columns = saved.get('feature_columns')
                self.model_type = saved.get('model_type', self.model_type)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def update_model(self, X, y):
        """Update the model with new data."""
        if self.model is None:
            return self.train(X, y)
        
        if self.model_type in ['lstm', 'xlstm']:
            # For LSTM models, we need to use fit with the existing model
            X_reshaped = self._prepare_sequence_data(X)
            self.model.fit(X_reshaped, y, epochs=5)  # Fewer epochs for fine-tuning
        elif hasattr(self.model, 'partial_fit'):
            # For models that support online learning
            X_scaled = self.scaler.transform(X)
            self.model.partial_fit(X_scaled, y)
        else:
            # For other models, retrain from scratch
            return self.train(X, y)
        
        self.save_model()
        return "Model updated successfully"