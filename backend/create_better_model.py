#!/usr/bin/env python3
"""
Create a better fraud detection model that's more responsive to features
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

def create_realistic_model():
    """Create a model with realistic fraud patterns"""
    
    np.random.seed(42)
    
    # Create feature extractor to get realistic features
    extractor = FraudFeatureExtractor()
    
    # Generate realistic training data
    X = []
    y = []
    
    # Normal cases (70%)
    normal_cases = [
        {
            'first_name': 'John', 'last_name': 'Smith', 'ssn': '123-45-6789',
            'email': 'john.smith@gmail.com', 'phone': '555-123-4567',
            'address': '123 Main St, City, State 12345', 'dob': '1985-03-15',
            'application_amount': '5000', 'income': '60000', 'ip_address': '192.168.1.100'
        },
        {
            'first_name': 'Sarah', 'last_name': 'Johnson', 'ssn': '234-56-7890',
            'email': 'sarah.johnson@yahoo.com', 'phone': '213-555-0002',
            'address': '456 Oak Ave, Los Angeles, CA 90001', 'dob': '1990-07-22',
            'application_amount': '3000', 'income': '45000', 'ip_address': '10.0.1.50'
        },
        {
            'first_name': 'Michael', 'last_name': 'Brown', 'ssn': '345-67-8901',
            'email': 'mike.brown@hotmail.com', 'phone': '312-555-0003',
            'address': '789 Pine St, Chicago, IL 60601', 'dob': '1988-12-10',
            'application_amount': '7500', 'income': '55000', 'ip_address': '172.16.0.25'
        }
    ]
    
    # Fraudulent cases (30%)
    fraud_cases = [
        {
            'first_name': 'Fake', 'last_name': 'Name', 'ssn': '999-99-9999',
            'email': 'temp123@tempmail.com', 'phone': '000-000-0000',
            'address': 'PO Box 999', 'dob': '2010-01-01',
            'application_amount': '50000', 'income': '25000', 'ip_address': '127.0.0.1'
        },
        {
            'first_name': 'Test', 'last_name': 'User', 'ssn': '111-11-1111',
            'email': 'throwaway@guerrillamail.com', 'phone': '123-456-7890',
            'address': '123 Fake St', 'dob': '1900-01-01',
            'application_amount': '75000', 'income': '30000', 'ip_address': '0.0.0.0'
        },
        {
            'first_name': '', 'last_name': '', 'ssn': '',
            'email': '', 'phone': '', 'address': '', 'dob': '',
            'application_amount': '100000', 'income': '20000', 'ip_address': ''
        }
    ]
    
    # Generate variations of normal cases
    for _ in range(700):
        base_case = np.random.choice(normal_cases)
        # Add some variation
        case = base_case.copy()
        case['application_amount'] = str(np.random.randint(1000, 15000))
        case['income'] = str(np.random.randint(35000, 80000))
        
        try:
            features = extractor.extract_features(case)
            X.append(features[0])
            y.append(0)  # Normal
        except:
            continue
    
    # Generate variations of fraud cases
    for _ in range(300):
        base_case = np.random.choice(fraud_cases)
        case = base_case.copy()
        # Add some variation to fraud cases
        case['application_amount'] = str(np.random.randint(20000, 100000))
        case['income'] = str(np.random.randint(15000, 40000))
        
        try:
            features = extractor.extract_features(case)
            X.append(features[0])
            y.append(1)  # Fraud
        except:
            continue
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Generated {len(X)} samples with {sum(y)} fraudulent cases ({sum(y)/len(y)*100:.1f}%)")
    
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
    
    # Test the model with different cases
    print("\nTesting model predictions:")
    
    test_cases = [
        {
            'name': 'Normal Case',
            'data': {
                'first_name': 'John', 'last_name': 'Smith', 'ssn': '123-45-6789',
                'email': 'john.smith@gmail.com', 'phone': '555-123-4567',
                'address': '123 Main St, City, State 12345', 'dob': '1990-01-01',
                'application_amount': '5000', 'income': '50000', 'ip_address': '192.168.1.1'
            }
        },
        {
            'name': 'High Risk Case',
            'data': {
                'first_name': 'Fake', 'last_name': 'User', 'ssn': '999-99-9999',
                'email': 'temp@tempmail.com', 'phone': '000-000-0000',
                'address': 'PO Box 123', 'dob': '2010-01-01',
                'application_amount': '50000', 'income': '20000', 'ip_address': '127.0.0.1'
            }
        },
        {
            'name': 'Medium Risk Case',
            'data': {
                'first_name': 'Jane', 'last_name': 'Doe', 'ssn': '456-78-9012',
                'email': 'jane@example.com', 'phone': '555-987-6543',
                'address': '456 Test Ave', 'dob': '1995-06-15',
                'application_amount': '15000', 'income': '40000', 'ip_address': '10.0.0.1'
            }
        }
    ]
    
    for case in test_cases:
        try:
            features = extractor.extract_features(case['data'])
            proba = model.predict_proba(features)[0][1]
            print(f"{case['name']}: {proba:.3f} ({proba*100:.1f}%)")
        except Exception as e:
            print(f"{case['name']}: Error - {e}")
    
    return model

if __name__ == "__main__":
    create_realistic_model()