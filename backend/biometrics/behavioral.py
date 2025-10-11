"""
Behavioral biometrics analysis for fraud detection.
Captures and analyzes user interaction patterns.
"""
import time
import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import deque
from datetime import datetime

class BehavioralBiometrics:
    """Captures and analyzes behavioral biometrics for fraud detection."""
    
    def __init__(self, user_id: str, window_size: int = 100):
        """Initialize the behavioral biometrics tracker.
        
        Args:
            user_id: Unique identifier for the user/session
            window_size: Number of recent events to keep in memory
        """
        self.user_id = user_id
        self.window_size = window_size
        self.session_start = time.time()
        self.last_activity = self.session_start
        
        # Initialize data structures for different biometric modalities
        self.keystroke_data = {
            'timestamps': deque(maxlen=window_size),
            'intervals': deque(maxlen=window_size),
            'durations': deque(maxlen=window_size),
            'flight_times': deque(maxlen=window_size - 1),
            'digraphs': {},
            'last_key': None,
            'last_key_time': None,
            'backspace_count': 0,
            'total_keystrokes': 0
        }
        
        self.mouse_data = {
            'movements': [],
            'clicks': [],
            'scrolls': [],
            'speeds': deque(maxlen=window_size),
            'accelerations': deque(maxlen=window_size - 1),
            'angles': deque(maxlen=window_size - 2),
            'last_position': None,
            'last_time': None,
            'total_distance': 0.0,
            'click_count': 0
        }
        
        self.form_interaction = {
            'field_visits': {},
            'field_sequence': [],
            'tab_switches': 0,
            'copy_paste_events': 0,
            'autofill_used': False,
            'form_start_time': None,
            'form_completion_time': None,
            'field_times': {},
            'field_changes': 0,
            'total_keystrokes_per_field': {}
        }
        
        # Device and environment data
        self.device_data = {
            'device_id': None,
            'browser': None,
            'os': None,
            'screen_resolution': None,
            'timezone': None,
            'language': None,
            'plugins': [],
            'fonts': [],
            'canvas_fingerprint': None,
            'webgl_fingerprint': None,
            'battery_level': None,
            'connection_type': None
        }
        
        # Behavioral profile (will be updated as data is collected)
        self.behavioral_profile = {}
        self.anomaly_scores = {}
        self.risk_score = 0.0
    
    # ===== Keystroke Dynamics =====
    
    def record_keystroke(self, key: str, key_code: int, key_down: bool = True, 
                        timestamp: Optional[float] = None) -> None:
        """Record a keystroke event.
        
        Args:
            key: The key that was pressed/released
            key_code: The key code
            key_down: Whether this is a key down event
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        self.keystroke_data['total_keystrokes'] += 1
        
        if key == 'Backspace':
            self.keystroke_data['backspace_count'] += 1
        
        if key_down:
            # Record key down
            self.keystroke_data['timestamps'].append(timestamp)
            self.keystroke_data['durations'].append(0)  # Will be updated on key up
            
            # Calculate flight time (time between key up and next key down)
            if self.keystroke_data['last_key_time'] is not None and self.keystroke_data['last_key'] is not None:
                flight_time = timestamp - self.keystroke_data['last_key_time']
                self.keystroke_data['flight_times'].append(flight_time)
                
                # Record digraph (pair of consecutive keys)
                digraph = (self.keystroke_data['last_key'], key)
                if digraph not in self.keystroke_data['digraphs']:
                    self.keystroke_data['digraphs'][digraph] = []
                self.keystroke_data['digraphs'][digraph].append(flight_time)
            
            self.keystroke_data['last_key'] = key
            self.keystroke_data['last_key_down_time'] = timestamp
        else:
            # Record key up - update the duration of the last key press
            if self.keystroke_data['timestamps'] and self.keystroke_data['durations']:
                key_down_time = self.keystroke_data['timestamps'][-1]
                duration = timestamp - key_down_time
                self.keystroke_data['durations'][-1] = duration
                self.keystroke_data['last_key_time'] = timestamp
    
    # ===== Mouse Movement Analysis =====
    
    def record_mouse_move(self, x: int, y: int, timestamp: Optional[float] = None) -> None:
        """Record mouse movement.
        
        Args:
            x: X coordinate
            y: Y coordinate
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        current_pos = (x, y)
        
        if self.mouse_data['last_position'] is not None:
            # Calculate distance moved
            prev_x, prev_y = self.mouse_data['last_position']
            dx = x - prev_x
            dy = y - prev_y
            distance = (dx**2 + dy**2) ** 0.5
            
            # Calculate speed (pixels per second)
            if self.mouse_data['last_time'] is not None:
                dt = timestamp - self.mouse_data['last_time']
                if dt > 0:
                    speed = distance / dt
                    self.mouse_data['speeds'].append(speed)
                    
                    # Calculate acceleration if we have at least two speed measurements
                    if len(self.mouse_data['speeds']) >= 2:
                        prev_speed = self.mouse_data['speeds'][-2] if len(self.mouse_data['speeds']) > 1 else 0
                        if dt > 0:
                            acceleration = (speed - prev_speed) / dt
                            self.mouse_data['accelerations'].append(acceleration)
                    
                    # Calculate movement angle if we have at least two positions
                    if len(self.mouse_data['movements']) >= 1:
                        prev_dx, prev_dy = self.mouse_data['movements'][-1][:2]
                        if prev_dx != 0 or prev_dy != 0:
                            dot = prev_dx * dx + prev_dy * dy
                            mag1 = (prev_dx**2 + prev_dy**2) ** 0.5
                            mag2 = (dx**2 + dy**2) ** 0.5
                            if mag1 > 0 and mag2 > 0:
                                cos_angle = dot / (mag1 * mag2)
                                # Clamp to avoid floating point errors
                                cos_angle = max(-1.0, min(1.0, cos_angle))
                                angle = np.arccos(cos_angle)
                                self.mouse_data['angles'].append(angle)
            
            self.mouse_data['total_distance'] += distance
            self.mouse_data['movements'].append((dx, dy, timestamp))
        
        self.mouse_data['last_position'] = current_pos
        self.mouse_data['last_time'] = timestamp
    
    def record_mouse_click(self, button: str, x: int, y: int, 
                          timestamp: Optional[float] = None) -> None:
        """Record a mouse click event.
        
        Args:
            button: Which button was clicked ('left', 'middle', 'right')
            x: X coordinate of click
            y: Y coordinate of click
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        self.mouse_data['click_count'] += 1
        self.mouse_data['clicks'].append({
            'button': button,
            'x': x,
            'y': y,
            'timestamp': timestamp
        })
    
    def record_scroll(self, delta_x: float, delta_y: float, 
                     timestamp: Optional[float] = None) -> None:
        """Record a scroll event.
        
        Args:
            delta_x: Horizontal scroll amount
            delta_y: Vertical scroll amount
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        self.mouse_data['scrolls'].append({
            'delta_x': delta_x,
            'delta_y': delta_y,
            'timestamp': timestamp
        })
    
    # ===== Form Interaction Analysis =====
    
    def record_field_focus(self, field_id: str, field_type: str, 
                          timestamp: Optional[float] = None) -> None:
        """Record when a form field receives focus.
        
        Args:
            field_id: Unique identifier for the field
            field_type: Type of field ('text', 'email', 'password', etc.)
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        
        # Initialize field data if not exists
        if field_id not in self.form_interaction['field_visits']:
            self.form_interaction['field_visits'][field_id] = {
                'type': field_type,
                'visit_count': 0,
                'first_visit': timestamp,
                'last_visit': timestamp,
                'total_focus_time': 0.0,
                'last_focus_start': timestamp,
                'keystroke_count': 0
            }
            
            # Record field sequence for navigation pattern analysis
            self.form_interaction['field_sequence'].append({
                'field_id': field_id,
                'timestamp': timestamp,
                'action': 'focus'
            })
        
        # Update field visit data
        field_data = self.form_interaction['field_visits'][field_id]
        field_data['visit_count'] += 1
        field_data['last_visit'] = timestamp
        field_data['last_focus_start'] = timestamp
        
        # Check for tab switch (rapid focus changes between fields)
        if len(self.form_interaction['field_sequence']) >= 2:
            prev_field = self.form_interaction['field_sequence'][-2]
            if (prev_field['field_id'] != field_id and 
                timestamp - prev_field['timestamp'] < 0.5):  # Less than 500ms between focus changes
                self.form_interaction['tab_switches'] += 1
    
    def record_field_blur(self, field_id: str, timestamp: Optional[float] = None) -> None:
        """Record when a form field loses focus.
        
        Args:
            field_id: Unique identifier for the field
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        
        if field_id in self.form_interaction['field_visits']:
            field_data = self.form_interaction['field_visits'][field_id]
            focus_duration = timestamp - field_data.get('last_focus_start', timestamp)
            field_data['total_focus_time'] += max(0, focus_duration)
            
            # Record field sequence for navigation pattern analysis
            self.form_interaction['field_sequence'].append({
                'field_id': field_id,
                'timestamp': timestamp,
                'action': 'blur',
                'focus_duration': focus_duration
            })
    
    def record_field_change(self, field_id: str, value: str, 
                           timestamp: Optional[float] = None) -> None:
        """Record when a form field's value changes.
        
        Args:
            field_id: Unique identifier for the field
            value: New field value
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        self.form_interaction['field_changes'] += 1
        
        if field_id in self.form_interaction['field_visits']:
            field_data = self.form_interaction['field_visits'][field_id]
            field_data['keystroke_count'] = field_data.get('keystroke_count', 0) + 1
            
            # Initialize or update keystroke count for this field
            if field_id not in self.form_interaction['total_keystrokes_per_field']:
                self.form_interaction['total_keystrokes_per_field'][field_id] = 0
            self.form_interaction['total_keystrokes_per_field'][field_id] += 1
            
            # Record field sequence for navigation pattern analysis
            self.form_interaction['field_sequence'].append({
                'field_id': field_id,
                'timestamp': timestamp,
                'action': 'change',
                'value_length': len(value) if value else 0
            })
    
    def record_copy_paste(self, field_id: str, is_paste: bool = True, 
                         timestamp: Optional[float] = None) -> None:
        """Record a copy/paste event in a form field.
        
        Args:
            field_id: Unique identifier for the field
            is_paste: Whether this is a paste (True) or copy (False) event
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        
        if is_paste:
            self.form_interaction['copy_paste_events'] += 1
            
            # Record field sequence for navigation pattern analysis
            self.form_interaction['field_sequence'].append({
                'field_id': field_id,
                'timestamp': timestamp,
                'action': 'paste'
            })
    
    def record_autofill(self, field_id: str, timestamp: Optional[float] = None) -> None:
        """Record when autofill is used in a form field.
        
        Args:
            field_id: Unique identifier for the field
            timestamp: Optional timestamp (defaults to current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        self.last_activity = timestamp
        self.form_interaction['autofill_used'] = True
        
        # Record field sequence for navigation pattern analysis
        self.form_interaction['field_sequence'].append({
            'field_id': field_id,
            'timestamp': timestamp,
            'action': 'autofill'
        })
    
    # ===== Device Fingerprinting =====
    
    def set_device_data(self, **kwargs) -> None:
        """Set device fingerprinting data.
        
        Args:
            **kwargs: Device data including:
                - device_id: Unique device identifier
                - browser: Browser name and version
                - os: Operating system
                - screen_resolution: Screen resolution (width x height)
                - timezone: User's timezone
                - language: Browser language
                - plugins: List of installed plugins
                - fonts: List of installed fonts
                - canvas_fingerprint: Canvas fingerprint hash
                - webgl_fingerprint: WebGL fingerprint hash
                - battery_level: Device battery level (0-1)
                - connection_type: Network connection type
        """
        for key, value in kwargs.items():
            if key in self.device_data:
                self.device_data[key] = value
    
    # ===== Behavioral Analysis =====
    
    def analyze_behavior(self) -> Dict[str, Any]:
        """Analyze collected behavioral data and generate a risk score."""
        analysis = {
            'session_duration': time.time() - self.session_start,
            'inactivity_periods': self._analyze_inactivity(),
            'keystroke_analysis': self._analyze_keystrokes(),
            'mouse_analysis': self._analyze_mouse_behavior(),
            'form_analysis': self._analyze_form_interaction(),
            'device_analysis': self._analyze_device_data(),
            'anomalies': {},
            'risk_factors': [],
            'overall_risk_score': 0.0
        }
        
        # Detect anomalies in each modality
        keystroke_anomalies = self._detect_keystroke_anomalies(analysis['keystroke_analysis'])
        mouse_anomalies = self._detect_mouse_anomalies(analysis['mouse_analysis'])
        form_anomalies = self._detect_form_anomalies(analysis['form_analysis'])
        
        analysis['anomalies'].update({
            'keystroke': keystroke_anomalies,
            'mouse': mouse_anomalies,
            'form': form_anomalies
        })
        
        # Calculate overall risk score (0-1)
        risk_factors = []
        
        # Keystroke risk factors
        if keystroke_anomalies['is_anomalous']:
            risk_factors.append(('keystroke_anomaly', 0.7))
        
        # Mouse behavior risk factors
        if mouse_anomalies['is_anomalous']:
            risk_factors.append(('mouse_anomaly', 0.6))
            
        # Form interaction risk factors
        if form_anomalies['is_anomalous']:
            risk_factors.append(('form_anomaly', 0.8))
            
        # Device fingerprinting risk factors
        device_risk = self._assess_device_risk(analysis['device_analysis'])
        if device_risk > 0.5:
            risk_factors.append(('device_risk', device_risk))
        
        # Calculate overall risk score (weighted average of risk factors)
        if risk_factors:
            total_weight = sum(weight for _, weight in risk_factors)
            weighted_sum = sum(weight * risk for risk, weight in risk_factors)
            analysis['overall_risk_score'] = min(1.0, weighted_sum / total_weight)
        
        analysis['risk_factors'] = [factor[0] for factor in risk_factors]
        self.risk_score = analysis['overall_risk_score']
        self.behavioral_profile = analysis
        
        return analysis
    
    def _analyze_inactivity(self) -> Dict[str, float]:
        """Analyze inactivity periods during the session."""
        # This is a simplified version - in practice, you'd track all activity timestamps
        session_duration = time.time() - self.session_start
        return {
            'total_session_duration': session_duration,
            'last_activity_seconds_ago': time.time() - self.last_activity,
            'activity_ratio': 0.8  # Placeholder - would calculate based on actual activity
        }
    
    def _analyze_keystrokes(self) -> Dict[str, Any]:
        """Analyze keystroke dynamics."""
        if not self.keystroke_data['timestamps']:
            return {}
            
        durations = np.array(self.keystroke_data['durations'])
        flight_times = np.array(self.keystroke_data['flight_times'])
        
        # Calculate basic statistics
        stats = {
            'total_keystrokes': self.keystroke_data['total_keystrokes'],
            'backspace_ratio': self.keystroke_data['backspace_count'] / max(1, self.keystroke_data['total_keystrokes']),
            'avg_duration': float(np.mean(durations)) if len(durations) > 0 else 0,
            'std_duration': float(np.std(durations)) if len(durations) > 1 else 0,
            'avg_flight_time': float(np.mean(flight_times)) if len(flight_times) > 0 else 0,
            'std_flight_time': float(np.std(flight_times)) if len(flight_times) > 1 else 0,
            'unique_digraphs': len(self.keystroke_data['digraphs']),
            'avg_digraph_times': {}
        }
        
        # Calculate average times for common digraphs
        for digraph, times in list(self.keystroke_data['digraphs'].items())[:10]:  # Limit to top 10
            if times:
                stats['avg_digraph_times'][f"{digraph[0]}_{digraph[1]}"] = float(np.mean(times))
        
        return stats
    
    def _analyze_mouse_behavior(self) -> Dict[str, Any]:
        """Analyze mouse movement and interaction patterns."""
        if not self.mouse_data['movements']:
            return {}
            
        speeds = np.array(self.mouse_data['speeds'])
        accelerations = np.array(self.mouse_data['accelerations'])
        angles = np.array(self.mouse_data['angles'])
        
        return {
            'total_distance': self.mouse_data['total_distance'],
            'total_clicks': self.mouse_data['click_count'],
            'total_scrolls': len(self.mouse_data['scrolls']),
            'avg_speed': float(np.mean(speeds)) if len(speeds) > 0 else 0,
            'std_speed': float(np.std(speeds)) if len(speeds) > 1 else 0,
            'max_speed': float(np.max(speeds)) if len(speeds) > 0 else 0,
            'avg_acceleration': float(np.mean(accelerations)) if len(accelerations) > 0 else 0,
            'std_acceleration': float(np.std(accelerations)) if len(accelerations) > 1 else 0,
            'avg_angle': float(np.mean(angles)) if len(angles) > 0 else 0,
            'std_angle': float(np.std(angles)) if len(angles) > 1 else 0,
            'click_positions': [(c['x'], c['y']) for c in self.mouse_data['clicks']][:100]  # Limit to first 100
        }
    
    def _analyze_form_interaction(self) -> Dict[str, Any]:
        """Analyze form filling behavior."""
        if not self.form_interaction['field_sequence']:
            return {}
            
        field_stats = {}
        for field_id, data in self.form_interaction['field_visits'].items():
            field_stats[field_id] = {
                'type': data['type'],
                'visit_count': data['visit_count'],
                'total_focus_time': data['total_focus_time'],
                'avg_focus_time': data['total_focus_time'] / max(1, data['visit_count']),
                'keystroke_count': data.get('keystroke_count', 0),
                'keystrokes_per_second': data.get('keystroke_count', 0) / max(1, data['total_focus_time']) if data['total_focus_time'] > 0 else 0
            }
        
        return {
            'total_fields': len(self.form_interaction['field_visits']),
            'total_tab_switches': self.form_interaction['tab_switches'],
            'total_copy_paste_events': self.form_interaction['copy_paste_events'],
            'autofill_used': self.form_interaction['autofill_used'],
            'field_stats': field_stats,
            'field_sequence': self.form_interaction['field_sequence'][:100]  # Limit sequence length
        }
    
    def _analyze_device_data(self) -> Dict[str, Any]:
        """Analyze device fingerprinting data for risk factors."""
        return {
            'browser': self.device_data['browser'],
            'os': self.device_data['os'],
            'screen_resolution': self.device_data['screen_resolution'],
            'timezone': self.device_data['timezone'],
            'language': self.device_data['language'],
            'num_plugins': len(self.device_data['plugins']),
            'num_fonts': len(self.device_data['fonts']),
            'has_canvas_fingerprint': bool(self.device_data['canvas_fingerprint']),
            'has_webgl_fingerprint': bool(self.device_data['webgl_fingerprint']),
            'battery_level': self.device_data['battery_level'],
            'connection_type': self.device_data['connection_type']
        }
    
    def _detect_keystroke_anomalies(self, analysis: Dict) -> Dict:
        """Detect anomalies in keystroke dynamics."""
        if not analysis:
            return {'is_anomalous': False, 'reasons': []}
        
        anomalies = []
        
        # Check for unusually fast typing (bot-like behavior)
        if analysis.get('avg_duration', 0) > 0 and analysis['avg_duration'] < 50:  # Less than 50ms per key
            anomalies.append('typing_speed_too_fast')
            
        # Check for very consistent timing (machine-like behavior)
        if analysis.get('std_duration', 0) > 0 and analysis['std_duration'] < 10:  # Very low variance
            anomalies.append('typing_pattern_too_consistent')
            
        # Check for unusual backspace ratio
        if analysis.get('backspace_ratio', 0) > 0.3:  # More than 30% backspaces
            anomalies.append('high_backspace_ratio')
            
        return {
            'is_anomalous': len(anomalies) > 0,
            'reasons': anomalies,
            'anomaly_score': min(1.0, len(anomalies) * 0.3)  # Score between 0-1
        }
    
    def _detect_mouse_anomalies(self, analysis: Dict) -> Dict:
        """Detect anomalies in mouse behavior."""
        if not analysis:
            return {'is_anomalous': False, 'reasons': []}
            
        anomalies = []
        
        # Check for straight-line mouse movements (bot-like)
        if analysis.get('avg_angle', 0) > 0 and analysis['avg_angle'] < 0.1:  # Very straight movements
            anomalies.append('mouse_movements_too_straight')
            
        # Check for unnaturally fast mouse movements
        if analysis.get('max_speed', 0) > 2000:  # Pixels per second
            anomalies.append('mouse_movements_too_fast')
            
        # Check for lack of mouse movement (keyboard-only interaction)
        if analysis.get('total_distance', 0) < 100 and analysis.get('total_clicks', 0) == 0:
            anomalies.append('lack_of_mouse_interaction')
            
        return {
            'is_anomalous': len(anomalies) > 0,
            'reasons': anomalies,
            'anomaly_score': min(1.0, len(anomalies) * 0.3)  # Score between 0-1
        }
    
    def _detect_form_anomalies(self, analysis: Dict) -> Dict:
        """Detect anomalies in form filling behavior."""
        if not analysis:
            return {'is_anomalous': False, 'reasons': []}
            
        anomalies = []
        
        # Check for very fast form filling
        if analysis.get('total_fields', 0) > 0:
            avg_fill_time = sum(
                stats['total_focus_time'] 
                for stats in analysis.get('field_stats', {}).values()
            ) / analysis['total_fields']
            
            if avg_fill_time < 0.5:  # Less than 500ms per field on average
                anomalies.append('form_filled_too_quickly')
        
        # Check for unusual tab switching
        if analysis.get('total_tab_switches', 0) > analysis.get('total_fields', 1) * 2:
            anomalies.append('excessive_tab_switching')
            
        # Check for copy-paste in sensitive fields
        sensitive_fields = ['password', 'ssn', 'credit_card', 'cvv']
        if any(field in str(analysis.get('field_stats', {})).lower() for field in sensitive_fields):
            if analysis.get('total_copy_paste_events', 0) > 0:
                anomalies.append('copy_paste_in_sensitive_field')
        
        return {
            'is_anomalous': len(anomalies) > 0,
            'reasons': anomalies,
            'anomaly_score': min(1.0, len(anomalies) * 0.4)  # Score between 0-1
        }
    
    def _assess_device_risk(self, analysis: Dict) -> float:
        """Assess risk based on device fingerprinting data."""
        if not analysis:
            return 0.0
            
        risk_score = 0.0
        risk_factors = []
        
        # Browser/OS mismatch
        if analysis.get('browser') and analysis.get('os'):
            browser = analysis['browser'].lower()
            os_name = analysis['os'].lower()
            
            # Check for mismatched browser/OS combinations
            if ('chrome' in browser and 'windows' not in os_name and 
                'mac' not in os_name and 'linux' not in os_name and 'android' not in os_name):
                risk_factors.append(('browser_os_mismatch', 0.6))
        
        # Suspicious screen resolution
        if analysis.get('screen_resolution'):
            width, height = map(int, analysis['screen_resolution'].split('x'))
            if width < 320 or height < 480:  # Unrealistically small
                risk_factors.append(('suspicious_resolution', 0.7))
        
        # No canvas/webgl fingerprint (common in headless browsers)
        if not analysis.get('has_canvas_fingerprint') and not analysis.get('has_webgl_fingerprint'):
            risk_factors.append(('missing_web_apis', 0.8))
            
        # Very few fonts installed (common in virtual machines)
        if analysis.get('num_fonts', 0) < 10:
            risk_factors.append(('few_fonts_installed', 0.5))
            
        # Calculate overall risk score
        if risk_factors:
            total_weight = sum(weight for _, weight in risk_factors)
            risk_score = sum(weight * risk for risk, weight in risk_factors) / total_weight
        
        return min(1.0, risk_score)
    
    def get_behavioral_fingerprint(self) -> str:
        """Generate a unique fingerprint based on behavioral patterns."""
        fingerprint_data = {
            'keystroke_pattern': {
                'avg_duration': self.behavioral_profile.get('keystroke_analysis', {}).get('avg_duration', 0),
                'avg_flight_time': self.behavioral_profile.get('keystroke_analysis', {}).get('avg_flight_time', 0),
                'common_digraphs': list(self.behavioral_profile.get('keystroke_analysis', {}).get('avg_digraph_times', {}).items())[:5]
            },
            'mouse_behavior': {
                'avg_speed': self.behavioral_profile.get('mouse_analysis', {}).get('avg_speed', 0),
                'click_pattern': len(self.behavioral_profile.get('mouse_analysis', {}).get('click_positions', []))
            },
            'form_interaction': {
                'avg_field_time': sum(
                    f['total_focus_time'] / max(1, f['visit_count'])
                    for f in self.behavioral_profile.get('form_analysis', {}).get('field_stats', {}).values()
                ) / max(1, len(self.behavioral_profile.get('form_analysis', {}).get('field_stats', {}))),
                'tab_switches': self.behavioral_profile.get('form_analysis', {}).get('total_tab_switches', 0)
            }
        }
        
        # Create a hash of the fingerprint data
        import hashlib
        import json
        
        fingerprint_str = json.dumps(fingerprint_data, sort_keys=True)
        return hashlib.sha256(fingerprint_str.encode()).hexdigest()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the behavioral data to a dictionary for storage/transmission."""
        return {
            'user_id': self.user_id,
            'session_start': self.session_start,
            'last_activity': self.last_activity,
            'keystroke_data': self.keystroke_data,
            'mouse_data': self.mouse_data,
            'form_interaction': self.form_interaction,
            'device_data': self.device_data,
            'behavioral_profile': self.behavioral_profile,
            'risk_score': self.risk_score
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'BehavioralBiometrics':
        """Create a BehavioralBiometrics instance from a dictionary."""
        instance = cls(user_id=data['user_id'])
        instance.session_start = data.get('session_start', time.time())
        instance.last_activity = data.get('last_activity', time.time())
        instance.keystroke_data = data.get('keystroke_data', instance.keystroke_data)
        instance.mouse_data = data.get('mouse_data', instance.mouse_data)
        instance.form_interaction = data.get('form_interaction', instance.form_interaction)
        instance.device_data = data.get('device_data', instance.device_data)
        instance.behavioral_profile = data.get('behavioral_profile', {})
        instance.risk_score = data.get('risk_score', 0.0)
        return instance
