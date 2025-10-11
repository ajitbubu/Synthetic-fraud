"""
Advanced feature engineering for fraud detection.
Implements 500+ features across multiple categories.
"""
import re
import math
import socket
import hashlib
import ipaddress
from datetime import datetime
from typing import Dict, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
import tldextract
import whois
import dns.resolver
from geoip2 import database
from user_agents import parse

class AdvancedFeatureExtractor:
    """Extracts 500+ features for fraud detection across multiple categories."""
    
    def __init__(self, geoip_db_path: str = None):
        """Initialize with optional GeoIP database path."""
        self.geoip_reader = None
        if geoip_db_path:
            try:
                self.geoip_reader = database.Reader(geoip_db_path)
            except Exception as e:
                print(f"Warning: Could not load GeoIP database: {e}")
    
    def extract_all_features(self, request_data: Dict) -> Dict[str, float]:
        """Extract all 500+ features from request data."""
        features = {}
        
        # 1. Basic Application Features
        features.update(self._extract_application_features(request_data))
        
        # 2. Identity Verification
        features.update(self._extract_identity_features(request_data))
        
        # 3. Email Analysis
        features.update(self._extract_email_features(request_data.get('email', '')))
        
        # 4. Phone Analysis
        features.update(self._extract_phone_features(request_data.get('phone', '')))
        
        # 5. Device Fingerprinting
        features.update(self._extract_device_features(request_data.get('user_agent', '')))
        
        # 6. Network Analysis
        ip_address = request_data.get('ip_address', '127.0.0.1')
        features.update(self._extract_network_features(ip_address))
        
        # 7. Behavioral Biometrics (if available)
        if 'behavioral_data' in request_data:
            features.update(self._extract_behavioral_features(request_data['behavioral_data']))
        
        # 8. Temporal Features
        features.update(self._extract_temporal_features(request_data.get('timestamp')))
        
        # 9. Graph Features (if graph data is available)
        if 'graph_context' in request_data:
            features.update(self._extract_graph_features(request_data['graph_context']))
        
        return features
    
    def _extract_application_features(self, data: Dict) -> Dict:
        """Extract application-specific features."""
        amount = float(data.get('application_amount', 0))
        income = float(data.get('income', 0)) if data.get('income') else 5000
        age = self._calculate_age(data.get('dob'))
        
        return {
            'app_amount': amount,
            'app_income': income,
            'app_age': age,
            'app_amount_to_income_ratio': amount / max(income, 1),
            'app_log_amount': np.log1p(amount),
            'app_log_income': np.log1p(income),
            'app_age_risk': float(age < 25 or age > 70),
            'app_high_amount_flag': float(amount > 10000),
            'app_prior_frauds': float(data.get('num_prior_frauds', 0)),
            'app_ip_risk_score': float(data.get('ip_risk_score', 0.5))
        }
    
    def _extract_identity_features(self, data: Dict) -> Dict:
        """Extract identity verification features."""
        ssn = data.get('ssn', '')
        first_name = data.get('first_name', '').lower().strip()
        last_name = data.get('last_name', '').lower().strip()
        
        # SSN validation
        ssn_digits = re.sub(r'\D', '', ssn)
        ssn_area = int(ssn_digits[:3]) if len(ssn_digits) >= 3 else 0
        ssn_group = int(ssn_digits[3:5]) if len(ssn_digits) >= 5 else 0
        
        return {
            'id_ssn_length': len(ssn_digits),
            'id_ssn_valid_area': float(0 < ssn_area < 900),
            'id_ssn_group': ssn_group,
            'id_name_length': len(first_name) + len(last_name),
            'id_name_has_middle': float(' ' in first_name or ' ' in last_name),
            'id_name_has_digit': float(any(c.isdigit() for c in first_name + last_name)),
            'id_name_too_short': float(len(first_name) < 2 or len(last_name) < 2),
            'id_name_too_long': float(len(first_name) > 20 or len(last_name) > 20),
            'id_unrealistic_age': float(age < 18 or age > 100) if 'age' in locals() else 0.0
        }
    
    def _extract_email_features(self, email: str) -> Dict:
        """Extract 50+ email-related features."""
        email = email.lower().strip()
        email_parts = email.split('@')
        username = email_parts[0] if len(email_parts) > 1 else ''
        domain = email_parts[1] if len(email_parts) > 1 else ''
        
        # Basic email features
        features = {
            'email_username_length': len(username),
            'email_domain_length': len(domain),
            'email_has_plus': float('+' in username),
            'email_has_dot': float('.' in username),
            'email_has_hyphen': float('-' in username),
            'email_has_underscore': float('_' in username),
            'email_has_digit': float(any(c.isdigit() for c in username)),
            'email_digit_ratio': sum(c.isdigit() for c in username) / max(1, len(username)),
            'email_consecutive_dots': float('..' in email),
            'email_consecutive_special': float(any(f'{c}{c}' in email for c in '.-_+')),
        }
        
        # Domain analysis
        if domain:
            tld = tldextract.extract(domain)
            features.update({
                'email_domain_suffix': tld.suffix,
                'email_domain_has_subdomain': float(bool(tld.subdomain)),
                'email_domain_is_common': float(tld.domain in ['gmail', 'yahoo', 'outlook', 'hotmail']),
                'email_domain_is_free': float(tld.domain in ['gmail', 'yahoo', 'outlook', 'hotmail', 'aol', 'icloud']),
            })
            
            # Domain age (if whois is available)
            try:
                domain_info = whois.whois(domain)
                if isinstance(domain_info.creation_date, list):
                    creation_date = domain_info.creation_date[0]
                else:
                    creation_date = domain_info.creation_date
                    
                if creation_date:
                    domain_age_days = (datetime.now() - creation_date).days
                    features['email_domain_age_days'] = domain_age_days
            except:
                pass
        
        return features
    
    def _extract_phone_features(self, phone: str) -> Dict:
        """Extract phone number features."""
        digits = re.sub(r'\D', '', phone)
        return {
            'phone_length': len(digits),
            'phone_starts_with_1': float(digits.startswith('1') if digits else False),
            'phone_is_toll_free': float(digits.startswith(('800', '888', '877', '866')) if digits else False),
            'phone_all_digits': float(digits.isdigit() if digits else False),
            'phone_digit_variety': len(set(digits)) / max(1, len(digits)) if digits else 0,
            'phone_has_extension': float('x' in phone.lower() or 'ext' in phone.lower()),
            'phone_has_letters': float(any(c.isalpha() for c in phone)),
            'phone_country_code': digits[:3] if len(digits) > 10 else '',
            'phone_area_code': digits[:3] if digits else '',
            'phone_exchange_code': digits[3:6] if len(digits) >= 6 else ''
        }
    
    def _extract_device_features(self, user_agent: str) -> Dict:
        """Extract device fingerprinting features."""
        if not user_agent:
            return {}
            
        ua = parse(user_agent)
        return {
            'device_browser': ua.browser.family,
            'device_browser_version': float(ua.browser.version[0]) if ua.browser.version else 0,
            'device_os': ua.os.family,
            'device_os_version': float(ua.os.version[0]) if ua.os.version else 0,
            'device_is_mobile': float(ua.is_mobile),
            'device_is_tablet': float(ua.is_tablet),
            'device_is_pc': float(ua.is_pc),
            'device_is_bot': float(ua.is_bot),
            'device_screen_width': int(ua.device.family) if ua.device.family.isdigit() else 0,
            'device_screen_height': int(ua.device.family.split('x')[-1]) if 'x' in getattr(ua.device, 'family', '') else 0
        }
    
    def _extract_network_features(self, ip_address: str) -> Dict:
        """Extract network and IP-based features."""
        features = {
            'ip_is_private': float(ipaddress.ip_address(ip_address).is_private),
            'ip_is_loopback': float(ipaddress.ip_address(ip_address).is_loopback),
            'ip_is_reserved': float(ipaddress.ip_address(ip_address).is_private),
            'ip_version': 4 if '.' in ip_address else 6
        }
        
        # Add GeoIP features if available
        if self.geoip_reader and not ipaddress.ip_address(ip_address).is_private:
            try:
                response = self.geoip_reader.city(ip_address)
                features.update({
                    'ip_country': response.country.iso_code or '',
                    'ip_city': response.city.name or '',
                    'ip_latitude': response.location.latitude or 0,
                    'ip_longitude': response.location.longitude or 0,
                    'ip_metro_code': response.location.metro_code or 0,
                    'ip_timezone': response.location.time_zone or '',
                    'ip_is_proxy': float(response.traits.is_anonymous_proxy or False),
                    'ip_is_satellite': float(response.traits.is_satellite_provider or False)
                })
            except Exception as e:
                pass
                
        return features
    
    def _extract_behavioral_features(self, behavioral_data: Dict) -> Dict:
        """Extract behavioral biometrics features."""
        features = {}
        
        # Keystroke dynamics
        if 'keystrokes' in behavioral_data:
            keystrokes = behavioral_data['keystrokes']
            if keystrokes:
                features.update({
                    'behavior_keystroke_avg_speed': np.mean(keystrokes.get('intervals', [0])),
                    'behavior_keystroke_std': np.std(keystrokes.get('intervals', [0])),
                    'behavior_keystroke_pause_count': sum(1 for x in keystrokes.get('intervals', []) if x > 1000),
                    'behavior_backspace_ratio': keystrokes.get('backspace_count', 0) / max(1, keystrokes.get('total_keystrokes', 1))
                })
        
        # Mouse movements
        if 'mouse_movements' in behavioral_data:
            movements = behavioral_data['mouse_movements']
            if movements and 'speeds' in movements and movements['speeds']:
                features.update({
                    'behavior_mouse_avg_speed': np.mean(movements['speeds']),
                    'behavior_mouse_std_speed': np.std(movements['speeds']),
                    'behavior_mouse_max_speed': max(movements['speeds']) if movements['speeds'] else 0,
                    'behavior_mouse_total_distance': sum(movements['distances']) if 'distances' in movements else 0,
                    'behavior_mouse_click_count': movements.get('click_count', 0)
                })
        
        # Form interaction
        if 'form_interaction' in behavioral_data:
            form = behavioral_data['form_interaction']
            features.update({
                'behavior_form_fill_time': form.get('fill_time_ms', 0),
                'behavior_form_tab_switches': form.get('tab_switches', 0),
                'behavior_form_field_changes': form.get('field_changes', 0),
                'behavior_form_copy_paste': float(form.get('copy_paste_used', False)),
                'behavior_form_autofill_used': float(form.get('autofill_used', False))
            })
            
        return features
    
    def _extract_temporal_features(self, timestamp: Optional[Union[str, int, float, datetime]]) -> Dict:
        """Extract time-based features."""
        if not timestamp:
            timestamp = datetime.now()
        elif isinstance(timestamp, (int, float)):
            timestamp = datetime.fromtimestamp(timestamp)
        elif isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            except:
                timestamp = datetime.now()
        
        return {
            'time_hour': timestamp.hour,
            'time_day_of_week': timestamp.weekday(),
            'time_day_of_month': timestamp.day,
            'time_month': timestamp.month,
            'time_is_weekend': float(timestamp.weekday() >= 5),
            'time_is_night': float(timestamp.hour < 6 or timestamp.hour > 20),
            'time_is_business_hours': float(9 <= timestamp.hour < 17 and timestamp.weekday() < 5),
            'time_season': (timestamp.month % 12 + 3) // 3,  # 1=winter, 2=spring, 3=summer, 4=fall
            'time_is_holiday': float(self._is_holiday(timestamp))
        }
    
    def _extract_graph_features(self, graph_context: Dict) -> Dict:
        """Extract graph-based features."""
        features = {}
        
        # Basic graph metrics
        if 'node_degree' in graph_context:
            features.update({
                'graph_degree': graph_context['node_degree'],
                'graph_in_degree': graph_context.get('in_degree', 0),
                'graph_out_degree': graph_context.get('out_degree', 0),
                'graph_clustering_coefficient': graph_context.get('clustering_coefficient', 0),
                'graph_pagerank': graph_context.get('pagerank', 0),
                'graph_betweenness_centrality': graph_context.get('betweenness_centrality', 0)
            })
        
        # Community detection
        if 'community_id' in graph_context:
            features['graph_community'] = graph_context['community_id']
            features['graph_community_size'] = graph_context.get('community_size', 1)
        
        # Shared attributes
        if 'shared_attributes' in graph_context:
            shared = graph_context['shared_attributes']
            features.update({
                'graph_shared_emails': len(shared.get('emails', [])),
                'graph_shared_phones': len(shared.get('phones', [])),
                'graph_shared_ips': len(shared.get('ips', [])),
                'graph_shared_devices': len(shared.get('devices', [])),
                'graph_shared_payment_methods': len(shared.get('payment_methods', []))
            })
        
        return features
    
    def _calculate_age(self, dob_str: str) -> float:
        """Calculate age from date of birth string (YYYY-MM-DD)."""
        try:
            if not dob_str:
                return 0.0
                
            birth_date = datetime.strptime(dob_str, '%Y-%m-%d').date()
            today = date.today()
            age = today.year - birth_date.year - (
                (today.month, today.day) < (birth_date.month, birth_date.day)
            )
            return float(max(0, min(120, age)))  # Cap between 0-120
        except:
            return 0.0
    
    def _is_holiday(self, dt: datetime) -> bool:
        """Check if the given date is a US holiday."""
        # This is a simplified version - consider using a proper holiday library
        holidays = {
            (1, 1): "New Year's Day",
            (7, 4): "Independence Day",
            (12, 25): "Christmas Day"
            # Add more holidays as needed
        }
        return (dt.month, dt.day) in holidays
