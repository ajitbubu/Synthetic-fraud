#!/usr/bin/env python3
"""
Create a model using the existing FraudDetectionEnsemble class
"""
import os
import sys
import numpy as np
from joblib import dump

# Add the backend directory to the path
sys.path.append(os.path.dirname(__file__))

from app import FraudDetectionEnsemble

def create_ensemble_model():
    """Create a model using the existing ensemble class"""
    
    # Generate simple synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 50
    
    # Create random features
    X = np.random.randn(n_samples, n_features)
    
    # Create labels (10% fraud)
    y = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    
    # Add some patterns to make fraudulent cases more distinguishable
    fraud_indices = np.where(y == 1)[0]
    for idx in fraud_indices:
        # Make fraudulent cases have higher values in first few features
        X[idx, :5] += np.random.normal(2, 0.5, 5)
    
    print(f"Generated {n_samples} samples with {sum(y)} fraudulent cases")
    
    # Create and train the ensemble model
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
    test_X = np.random.randn(5, n_features)
    test_proba = model.predict_proba(test_X)
    print(f"Sample predictions: {test_proba}")
    
    return model

if __name__ == "__main__":
    create_ensemble_model()