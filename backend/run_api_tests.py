import json
import requests

BASE_URL = "http://localhost:5000"

def print_header(title):
    print("\n" + "="*80)
    print(f" {title} ".center(80, "="))
    print("="*80)

def test_health():
    print_header("1. Testing Health Check")
    try:
        response = requests.get(f"{BASE_URL}/api/health")
        print(f"Status Code: {response.status_code}")
        print("Response:", json.dumps(response.json(), indent=2))
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_validate_field(field_name, field_value, context=None):
    print_header(f"2. Testing Field Validation - {field_name}")
    try:
        data = {
            "field_name": field_name,
            "field_value": field_value,
            "context": context or {}
        }
        response = requests.post(f"{BASE_URL}/api/validate-field", json=data)
        print(f"Field: {field_name} = '{field_value}'")
        print(f"Status Code: {response.status_code}")
        print("Response:", json.dumps(response.json(), indent=2))
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_analyze_application(app_data):
    print_header("3. Testing Application Analysis")
    try:
        print("Application Data:", json.dumps(app_data, indent=2))
        response = requests.post(f"{BASE_URL}/api/analyze-application", json=app_data)
        print(f"Status Code: {response.status_code}")
        print("Response:", json.dumps(response.json(), indent=2))
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_get_test_identities():
    print_header("4. Getting Test Identities")
    try:
        response = requests.get(f"{BASE_URL}/api/get-test-identities")
        print(f"Status Code: {response.status_code}")
        print("Response:", json.dumps(response.json(), indent=2))
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def main():
    # 1. Test health check
    test_health()
    
    # 2. Test field validation
    test_validate_field("ssn", "123-45-6789", {"first_name": "John", "last_name": "Smith"})
    test_validate_field("email", "test@tempmail.com", {})
    
    # 3. Test application analysis with a legitimate application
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
    
    # 4. Get test identities
    test_get_test_identities()

if __name__ == "__main__":
    main()
