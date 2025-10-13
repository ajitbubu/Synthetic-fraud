#!/usr/bin/env python3
"""
Create a simple fraud detection model without complex feature extraction
"""
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from joblib import dump

class SimpleModelWrapper:
    def __init__(self, model, scaler, n_features):
        self.model = model
        self.scaler = scaler
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = n_features
    
    def predict_proba(self, X):
        # Ensure X has the right shape
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        
        # Pad or truncate to expected number of features
        if X.shape[1] < self.n_features_in_:
            padding = np.zeros((X.shape[0], self.n_features_in_ - X.shape[1]))
            X = np.hstack([X, padding])
        elif X.shape[1] > self.n_features_in_:
            X = X[:, :self.n_features_in_]
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

def create_simple_model():
    """Create a simple model with basic features"""
    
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
    
    # Create and train a simple model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    
    print("Training model...")
    model.fit(X, y)
    
    # Create a scaler and fit it
    scaler = StandardScaler()
    scaler.fit(X)
    
    # Create a wrapper that mimics the expected interface
    wrapped_model = SimpleModelWrapper(model, scaler, n_features)
    
    # Save the model
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib"))
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    print(f"Saving model to {model_path}")
    dump(wrapped_model, model_path)
    
    print("Model created successfully!")
    
    # Test the model
    print("Testing model...")
    test_X = np.random.randn(5, n_features)
    test_proba = wrapped_model.predict_proba(test_X)
    print(f"Sample predictions: {test_proba}")
    
    return wrapped_model

if __name__ == "__main__":
    create_simple_model()