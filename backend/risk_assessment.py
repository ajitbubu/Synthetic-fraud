# backend/biometrics/risk_assessment.py
from datetime import datetime, timedelta
import numpy as np

class RiskAssessor:
    def __init__(self):
        self.behavioral_weights = {
            'typing_speed': 0.15,
            'mouse_movement': 0.2,
            'click_patterns': 0.15,
            'navigation_flow': 0.1,
            'form_interaction': 0.2,
            'device_fingerprint': 0.2
        }
        
    def assess_behavioral_risk(self, session_data):
        """Assess risk based on user behavior patterns."""
        risk_score = 0.0
        risk_factors = []
        
        # Check for rapid form filling
        if self._check_rapid_form_fill(session_data):
            risk_score += 0.3
            risk_factors.append('rapid_form_fill')
        
        # Check for erratic mouse movements
        if self._check_erratic_movements(session_data):
            risk_score += 0.25
            risk_factors.append('erratic_mouse_movements')
        
        # Check for copy-paste behavior in sensitive fields
        if self._check_copy_paste_behavior(session_data):
            risk_score += 0.2
            risk_factors.append('copy_paste_in_sensitive_fields')
        
        # Check for automation patterns
        if self._detect_automation(session_data):
            risk_score += 0.25
            risk_factors.append('automation_detected')
        
        return min(1.0, risk_score), risk_factors
    
    def _check_rapid_form_fill(self, session_data):
        """Check if forms are being filled too quickly."""
        form_events = [e for e in session_data.get('events', []) 
                      if e.get('type') in ['input', 'blur']]
        
        if len(form_events) < 3:
            return False
            
        time_diffs = []
        prev_time = None
        
        for event in form_events:
            if prev_time:
                time_diff = (datetime.fromisoformat(event['timestamp']) - 
                            datetime.fromisoformat(prev_time)).total_seconds()
                time_diffs.append(time_diff)
            prev_time = event['timestamp']
        
        if not time_diffs:
            return False
            
        avg_time = sum(time_diffs) / len(time_diffs)
        return avg_time < 0.5  # Less than 500ms between fields is suspicious
    
    def _check_erratic_movements(self, session_data):
        """Check for unnatural mouse movements."""
        move_events = [e for e in session_data.get('events', []) 
                      if e.get('type') == 'mousemove']
        
        if len(move_events) < 10:
            return False
            
        # Calculate movement angles and speeds
        angles = []
        speeds = []
        prev_event = None
        
        for event in move_events:
            if prev_event:
                dx = event.get('x', 0) - prev_event.get('x', 0)
                dy = event.get('y', 0) - prev_event.get('y', 0)
                dt = (datetime.fromisoformat(event['timestamp']) - 
                     datetime.fromisoformat(prev_event['timestamp'])).total_seconds()
                
                if dt > 0:
                    speed = (dx**2 + dy**2)**0.5 / dt
                    speeds.append(speed)
                    
                    if len(speeds) > 1:
                        angle = np.arctan2(dy, dx)
                        angles.append(angle)
            
            prev_event = event
        
        if not angles or not speeds:
            return False
            
        # Check for unnatural patterns
        angle_std = np.std(angles)
        speed_std = np.std(speeds)
        
        return (angle_std < 0.5 or angle_std > 2.5) and speed_std > 100
    
    def _check_copy_paste_behavior(self, session_data):
        """Check for copy-paste in sensitive fields."""
        sensitive_fields = ['password', 'credit-card', 'ssn', 'cvv']
        paste_events = [e for e in session_data.get('events', []) 
                       if e.get('type') == 'paste']
        
        for event in paste_events:
            target = event.get('target', {})
            if any(field in target.get('id', '').lower() or 
                  field in target.get('name', '').lower() 
                  for field in sensitive_fields):
                return True
        
        return False
    
    def _detect_automation(self, session_data):
        """Detect signs of automation or headless browsers."""
        # Check for missing or incomplete user agent
        if not session_data.get('user_agent'):
            return True
            
        # Check for headless browser indicators
        ua = session_data.get('user_agent', '').lower()
        headless_indicators = [
            'headless', 'phantom', 'puppeteer', 'selenium', 
            'webdriver', 'chrome-lighthouse'
        ]
        
        if any(indicator in ua for indicator in headless_indicators):
            return True
            
        # Check for missing or minimal mouse movement
        move_events = [e for e in session_data.get('events', []) 
                      if e.get('type') == 'mousemove']
        
        if len(move_events) < 5 and len(session_data.get('events', [])) > 20:
            return True
            
        return False