# backend/train_fraud_model.py
import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from .biometrics.models import FraudDetectionModel

def load_training_data(data_dir='data/behavioral'):
    """Load and prepare training data from stored sessions."""
    X, y = [], []
    
    for label in ['normal', 'fraudulent']:
        label_dir = os.path.join(data_dir, label)
        if not os.path.exists(label_dir):
            continue
            
        for filename in os.listdir(label_dir):
            if not filename.endswith('.json'):
                continue
                
            try:
                with open(os.path.join(label_dir, filename), 'r') as f:
                    data = json.load(f)
                
                # Create model instance to extract features
                model = FraudDetectionModel()
                
                # Prepare features
                session_data = data.get('session', {})
                device_data = data.get('device', {})
                
                # Get features
                features = model.prepare_features(session_data, device_data)
                X.append(features[0])  # Remove batch dimension
                y.append(1 if label == 'fraudulent' else 0)
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
    
    return np.array(X), np.array(y)

def train_fraud_detection_model(model_type='xgb'):
    """Train a new fraud detection model."""
    print("Loading training data...")
    X, y = load_training_data()
    
    if len(X) == 0:
        raise ValueError("No training data found")
    
    print(f"Training on {len(X)} samples ({sum(y)} fraudulent)")
    
    # Initialize and train the model
    model = FraudDetectionModel(model_type=model_type)
    report = model.train(X, y)
    
    print("Model training complete")
    print("Classification Report:")
    print(report)
    
    return model

if __name__ == "__main__":
    # Train a new model
    model = train_fraud_detection_model(model_type='xgb')
    print("Model saved to:", model.model_path)