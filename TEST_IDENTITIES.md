# Test Identities for Fraud Detection System

This document provides comprehensive test data for the Syntegrity fraud detection system. Use these identities to test different risk scenarios and validate the system's performance.

## 🟢 Legitimate Identities (Expected Risk: 0-30%)

### 1. John Smith - Perfect Credit Profile
- **Expected Risk**: Very Low (0-10%)
- **SSN**: 123-45-6789
- **Email**: john.smith@gmail.com
- **Phone**: 415-555-0123
- **Address**: 123 Main Street, San Francisco, CA 94102
- **DOB**: 1985-03-15
- **Application Amount**: $5,000
- **Income**: $75,000
- **Description**: Established identity with consistent information

### 2. Sarah Johnson - Young Professional
- **Expected Risk**: Low (5-15%)
- **SSN**: 234-56-7890
- **Email**: sarah.johnson@yahoo.com
- **Phone**: 213-555-0234
- **Address**: 456 Oak Avenue, Los Angeles, CA 90001
- **DOB**: 1992-07-22
- **Application Amount**: $3,000
- **Income**: $55,000
- **Description**: Young professional with good income-to-debt ratio

### 3. Michael Brown - Established Customer
- **Expected Risk**: Very Low (0-5%)
- **SSN**: 345-67-8901
- **Email**: mike.brown@hotmail.com
- **Phone**: 312-555-0345
- **Address**: 789 Pine Street, Chicago, IL 60601
- **DOB**: 1978-12-10
- **Application Amount**: $7,500
- **Income**: $85,000
- **Description**: Mature applicant with strong financial profile

### 4. Emily Davis - First Time Applicant
- **Expected Risk**: Low (10-20%)
- **SSN**: 456-78-9012
- **Email**: emily.davis@outlook.com
- **Phone**: 555-987-6543
- **Address**: 321 Elm Drive, Austin, TX 78701
- **DOB**: 1995-06-18
- **Application Amount**: $2,500
- **Income**: $45,000
- **Description**: New applicant with reasonable request

## 🟡 Medium Risk Identities (Expected Risk: 30-70%)

### 1. Jane Suspicious - Mixed Signals
- **Expected Risk**: Medium (40-60%)
- **SSN**: 567-89-0123
- **Email**: jane123@example.com
- **Phone**: 555-000-1234
- **Address**: 999 Unknown Ave, Somewhere, NY 10001
- **DOB**: 1980-05-15
- **Application Amount**: $25,000
- **Income**: $40,000
- **Description**: High loan amount relative to income, some suspicious patterns

### 2. Bob Risky - Velocity Concern
- **Expected Risk**: Medium (50-70%)
- **SSN**: 678-90-1234
- **Email**: bob.risky@gmail.com
- **Phone**: 999-888-7777
- **Address**: 456 Risk Street, Danger, TX 75001
- **DOB**: 1970-11-30
- **Application Amount**: $15,000
- **Income**: $35,000
- **Description**: Localhost IP, high amount-to-income ratio

### 3. Alice Questionable - New Email Pattern
- **Expected Risk**: Medium (30-50%)
- **SSN**: 789-01-2345
- **Email**: alice.q.2024@newdomain.xyz
- **Phone**: 555-123-9999
- **Address**: 789 Maybe Street, Uncertain, WA 98001
- **DOB**: 1988-02-29
- **Application Amount**: $12,000
- **Income**: $48,000
- **Description**: Unusual email domain, some inconsistencies

## 🔴 Synthetic/Fraudulent Identities (Expected Risk: 70-100%)

### 1. Fake User - Obvious Fraud
- **Expected Risk**: Very High (95-100%)
- **SSN**: 999-99-9999 (Invalid)
- **Email**: temp123@tempmail.com (Temporary email)
- **Phone**: 000-000-0000 (Invalid)
- **Address**: PO Box 999, Nowhere, XX 00000
- **DOB**: 2010-01-01 (Too young)
- **Application Amount**: $50,000
- **Income**: $25,000
- **Description**: Multiple fraud indicators: invalid SSN, temp email, suspicious phone

### 2. Test Person - Synthetic Identity
- **Expected Risk**: Very High (90-100%)
- **SSN**: 111-11-1111 (Invalid pattern)
- **Email**: throwaway@guerrillamail.com (Temporary email service)
- **Phone**: 123-456-7890 (Sequential pattern)
- **Address**: 123 Fake Street, Test City, FL 12345
- **DOB**: 1900-01-01 (Unrealistic age)
- **Application Amount**: $75,000
- **Income**: $30,000
- **Description**: Synthetic identity with unrealistic age and income mismatch

### 3. Empty Fields - Incomplete Application
- **Expected Risk**: Maximum (100%)
- **All fields**: Empty or blank
- **Application Amount**: $100,000
- **Description**: Missing required fields - automatic rejection

### 4. John Fraud - Mismatched Info
- **Expected Risk**: Very High (85-95%)
- **SSN**: 666-66-6666 (Invalid area code)
- **Email**: scammer@10minutemail.com (Temporary email)
- **Phone**: 800-555-0000 (Toll-free number)
- **Address**: P.O. Box 1, Scam City, CA 90210
- **DOB**: 2005-12-25 (Too young)
- **Application Amount**: $99,999
- **Income**: $15,000
- **Description**: Invalid SSN area code, temp email, unrealistic application amount

## 🧪 Testing Instructions

### Using the Web Interface
1. Start the backend server: `cd backend && python app.py`
2. Start the frontend: `cd frontend && npm start`
3. Open http://localhost:3000
4. Click on any test identity button to load the data
5. Submit the form to see the risk analysis

### Using the API Directly
```bash
# Get all test identities
curl http://localhost:8002/api/get-test-identities

# Test a specific identity
curl -X POST http://localhost:8002/api/analyze-application \
  -H "Content-Type: application/json" \
  -d '{
    "first_name": "John",
    "last_name": "Smith",
    "ssn": "123-45-6789",
    "email": "john.smith@gmail.com",
    "phone": "415-555-0123",
    "address": "123 Main Street, San Francisco, CA 94102",
    "dob": "1985-03-15",
    "application_amount": "5000",
    "income": "75000",
    "ip_address": "192.168.1.100"
  }'
```

## 📊 Expected Results

| Identity Type | Risk Score Range | Decision | Fraud Indicators |
|---------------|------------------|----------|------------------|
| Legitimate | 0-30% | APPROVE/REVIEW | 0-2 indicators |
| Medium Risk | 30-70% | REVIEW/DECLINE | 2-4 indicators |
| Synthetic/Fraud | 70-100% | DECLINE | 4+ indicators |

## 🔍 Fraud Indicators to Look For

- **Identity Mismatches**: SSN-Name-Address inconsistencies
- **Temporary Emails**: @tempmail.com, @guerrillamail.com, etc.
- **Invalid Phone Numbers**: Sequential patterns, toll-free numbers
- **Suspicious SSNs**: Invalid area codes (666, 900, 000)
- **Age Inconsistencies**: Too young/old for application
- **Income Mismatches**: Application amount vs. stated income
- **IP Address Issues**: Localhost, proxy, geographic mismatches

## ⚠️ Important Notes

- **These are test identities only** - Do not use real SSNs or personal information
- **SSNs are fictional** - Real SSN validation would require external services
- **Results may vary** - Model predictions can change based on training data
- **For demonstration purposes** - Not for production fraud detection

## 🔄 Updating Test Data

To add new test identities, modify the `get_test_identities()` function in `backend/app.py`. The system will automatically load new test cases on the next restart.