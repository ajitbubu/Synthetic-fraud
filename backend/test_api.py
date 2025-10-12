# backend/test_api.py
import requests
import json

BASE_URL = "http://localhost:5000"

def test_health():
    response = requests.get(f"{BASE_URL}/api/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_validate_field(field_name, field_value, context=None):
    data = {
        "field_name": field_name,
        "field_value": field_value,
        "context": context or {}
    }
    response = requests.post(f"{BASE_URL}/api/validate-field", json=data)
    print(f"Validate {field_name} = '{field_value}':")
    print(json.dumps(response.json(), indent=2))
    print()

def test_analyze_application(app_data):
    response = requests.post(f"{BASE_URL}/api/analyze-application", json=app_data)
    print("Analyze Application:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_get_test_identities():
    response = requests.get(f"{BASE_URL}/api/get-test-identities")
    print("Test Identities:")
    print(json.dumps(response.json(), indent=2))
    print()

if __name__ == "__main__":
    # Test health check
    test_health()
    
    # Test field validation
    test_validate_field("ssn", "123-45-6789", {"first_name": "John", "last_name": "Smith"})
    test_validate_field("email", "test@tempmail.com", {})
    
    # Get test identities
    test_get_test_identities()
    
    # Test with a legitimate application
    legit_app = {
        "first_name": "John",
        "last_name": "Smith",
        "ssn": "123-45-6789",
        "email": "john.smith@email.com",
        "phone": "415-555-0001",
        "address": "123 Main St, San Francisco, CA 94102",
        "dob": "1985-03-15",
        "application_amount": 1500,
        "income": 75000,
        "ip_address": "192.168.1.1"
    }
    test_analyze_application(legit_app)
    
    # Test with a synthetic identity
    synthetic_app = {
        "first_name": "Robert",
        "last_name": "Johnson",
        "ssn": "123-45-6789",  # Stolen SSN
        "email": "robert.temp@tempmail.com",
        "phone": "555-555-5555",
        "address": "999 Fake St, Miami, FL 33101",
        "dob": "1990-01-01",
        "application_amount": 2500,
        "income": 50000,
        "ip_address": "10.0.0.1"
    }
    test_analyze_application(synthetic_app)