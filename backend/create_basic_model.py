#!/usr/bin/env python3
"""
Simple script to create a basic fraud detection model without complex dependencies
"""
import os
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from joblib import dump

# Add the backend directory to the path
sys.path.append(os.path.dirname(__file__))

from app import FraudDetectionEnsemble, FraudFeatureExtractor

def generate_sample_data(n_samples=1000):
    """Generate synthetic training data"""
    np.random.seed(42)
    
    # Create feature extractor
    feature_extractor = FraudFeatureExtractor()
    
    X = []
    y = []
    
    for i in range(n_samples):
        # Generate synthetic application data
        is_fraud = np.random.random() < 0.1  # 10% fraud rate
        
        if is_fraud:
            # Fraudulent patterns
            data = {
                'first_name': 'John',
                'last_name': 'Doe',
                'ssn': '999-99-9999',  # Invalid SSN pattern
                'email': f'temp{i}@tempmail.com',  # Temp email
                'phone': '000-000-0000',  # Invalid phone
                'address': '123 Fake St',
                'dob': '1990-01-01',
                'application_amount': np.random.uniform(5000, 50000),
                'income': np.random.uniform(20000, 40000),
                'ip_address': '192.168.1.1'
            }
        else:
            # Normal patterns
            data = {
                'first_name': f'User{i}',
                'last_name': f'Name{i}',
                'ssn': f'{np.random.randint(100,999)}-{np.random.randint(10,99)}-{np.random.randint(1000,9999)}',
                'email': f'user{i}@gmail.com',
                'phone': f'{np.random.randint(200,999)}-{np.random.randint(200,999)}-{np.random.randint(1000,9999)}',
                'address': f'{np.random.randint(100,9999)} Main St',
                'dob': '1985-05-15',
                'application_amount': np.random.uniform(1000, 10000),
                'income': np.random.uniform(40000, 80000),
                'ip_address': f'10.0.{np.random.randint(1,255)}.{np.random.randint(1,255)}'
            }
        
        try:
            features = feature_extractor.extract_features(data)
            X.append(features)
            y.append(1 if is_fraud else 0)
        except Exception as e:
            print(f"Error extracting features for sample {i}: {e}")
            continue
    
    return np.array(X), np.array(y)

def main():
    print("Generating synthetic training data...")
    X, y = generate_sample_data(1000)
    
    print(f"Generated {len(X)} samples with {sum(y)} fraudulent cases")
    
    print("Training ensemble model...")
    model = FraudDetectionEnsemble()
    model.fit(X, y)
    
    # Save the model
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib"))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    print(f"Saving model to {model_path}")
    dump(model, model_path)
    
    print("Model created successfully!")
    
    # Test the model
    print("Testing model...")
    test_proba = model.predict_proba(X[:5])
    print(f"Sample predictions: {test_proba}")

if __name__ == "__main__":
    main()