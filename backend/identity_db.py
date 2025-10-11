# backend/identity_db.py
import re
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from datetime import datetime, date

@dataclass
class Identity:
    first_name: str
    last_name: str
    ssn: str
    email: str
    phone: str
    address: str
    dob: str  # YYYY-MM-DD
    applications: List[dict] = None

    def __post_init__(self):
        if self.applications is None:
            self.applications = []

class IdentityDatabase:
    def __init__(self):
        self.identities: Dict[str, Identity] = {}  # SSN -> Identity
        self.email_to_ssn: Dict[str, str] = {}     # Email -> SSN
        self.phone_to_ssn: Dict[str, str] = {}     # Phone -> SSN
        self.temp_domains = {'tempmail.com', 'throwaway.email', '10minutemail.com', 'guerrillamail.com'}
        self.initialize_known_identities()
    
    def initialize_known_identities(self):
        known = [
            Identity(
                first_name="John",
                last_name="Smith",
                ssn="123-45-6789",
                email="john.smith@email.com",
                phone="415-555-0001",
                address="123 Main St, San Francisco, CA 94102",
                dob="1985-03-15"
            ),
            Identity(
                first_name="Sarah",
                last_name="Johnson",
                ssn="234-56-7890",
                email="sarah.johnson@email.com",
                phone="213-555-0002",
                address="456 Oak Ave, Los Angeles, CA 90001",
                dob="1990-07-22"
            ),
            Identity(
                first_name="Michael",
                last_name="Williams",
                ssn="345-67-8901",
                email="michael.williams@email.com",
                phone="619-555-0003",
                address="789 Pine Rd, San Diego, CA 92101",
                dob="1982-11-30"
            )
        ]
        
        for identity in known:
            self.add_identity(identity)
    
    def add_identity(self, identity: Identity):
        self.identities[identity.ssn] = identity
        self.email_to_ssn[identity.email.lower()] = identity.ssn
        self.phone_to_ssn[identity.phone] = identity.ssn
    
    def get_identity_by_ssn(self, ssn: str) -> Optional[Identity]:
        return self.identities.get(ssn)
    
    def get_identity_by_email(self, email: str) -> Optional[Identity]:
        ssn = self.email_to_ssn.get(email.lower())
        return self.get_identity_by_ssn(ssn) if ssn else None
    
    def get_identity_by_phone(self, phone: str) -> Optional[Identity]:
        ssn = self.phone_to_ssn.get(phone)
        return self.get_identity_by_ssn(ssn) if ssn else None
    
    def is_temp_email(self, email: str) -> bool:
        domain = email.split('@')[-1].lower()
        return domain in self.temp_domains
    
    def validate_ssn_format(self, ssn: str) -> bool:
        clean = ssn.replace('-', '')
        if not clean.isdigit() or len(clean) != 9:
            return False
        if clean.startswith(('000', '666', '9')):
            return False
        return True
    
    def check_ssn_name_match(self, ssn: str, first_name: str, last_name: str) -> dict:
        identity = self.get_identity_by_ssn(ssn)
        if not identity:
            return {
                "match": False,
                "message": "SSN not found in records",
                "severity": "medium"
            }
        
        name_match = (identity.first_name.lower() == first_name.lower() and 
                     identity.last_name.lower() == last_name.lower())
        
        if not name_match:
            return {
                "match": False,
                "message": f"SSN belongs to {identity.first_name} {identity.last_name}, not {first_name} {last_name}",
                "severity": "critical",
                "expected_name": f"{identity.first_name} {identity.last_name}"
            }
        return {"match": True}
    
    def check_email_ssn_match(self, email: str, ssn: str) -> dict:
        identity = self.get_identity_by_ssn(ssn)
        if not identity:
            return {
                "match": False,
                "message": "SSN not found in records",
                "severity": "medium"
            }
        
        email_match = identity.email.lower() == email.lower()
        
        if not email_match:
            return {
                "match": False,
                "message": f"Email does not match the one on file for this SSN",
                "severity": "high"
            }
        return {"match": True}
    
    def check_phone_ssn_match(self, phone: str, ssn: str) -> dict:
        identity = self.get_identity_by_ssn(ssn)
        if not identity:
            return {
                "match": False,
                "message": "SSN not found in records",
                "severity": "medium"
            }
        
        phone_match = identity.phone == phone
        
        if not phone_match:
            return {
                "match": False,
                "message": "Phone number does not match the one on file for this SSN",
                "severity": "high"
            }
        return {"match": True}
    
    def check_temp_email(self, email: str) -> dict:
        is_temp = self.is_temp_email(email)
        return {
            "is_temp": is_temp,
            "message": "Temporary email domain detected" if is_temp else None,
            "severity": "high" if is_temp else None
        }
    
    def check_application_velocity(self, identifier: str, identifier_type: str = 'ip') -> dict:
        # In a real system, this would check application history
        # For demo purposes, we'll return a fixed low velocity
        return {
            "count": 0,
            "is_high_velocity": False,
            "message": None,
            "severity": None
        }
    
    def log_application(self, app_data: dict):
        # In a real system, this would store the application in a database
        # For demo, we'll just print it
        print(f"Application logged: {app_data}")

# Singleton instance
identity_db = IdentityDatabase()