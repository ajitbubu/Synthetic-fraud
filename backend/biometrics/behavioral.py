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
    
    def __init__(self, user_id: str, window_size: int = 100, data_dir: str = 'behavioral_data'):
        """Initialize the behavioral biometrics tracker.
        
        Args:
            user_id: Unique identifier for the user/session
            window_size: Number of recent events to keep in memory
            data_dir: Directory to store behavioral data
        """
        self.user_id = user_id
        self.window_size = window_size
        self.session_start = time.time()
        self.last_activity = self.session_start
        self.data_dir = Path(data_dir)
        
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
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
            'total_keystrokes': 0,
            'typing_speeds': deque(maxlen=100),  # Track WPM over time
            'current_word': [],
            'current_word_start': None,
            'word_times': []
        }
        
        self.mouse_data = {
            'movements': [],
            'movement_segments': [],  # For trajectory analysis
            'clicks': [],
            'scrolls': [],
            'scroll_patterns': [],  # Track scroll behavior patterns
            'speeds': deque(maxlen=window_size),
            'accelerations': deque(maxlen=window_size - 1),
            'angles': deque(maxlen=window_size - 2),
            'jerk': deque(maxlen=window_size - 3),  # For detecting unnatural movements
            'last_position': None,
            'last_time': None,
            'last_velocity': None,
            'total_distance': 0.0,
            'click_count': 0,
            'trajectory_points': []  # Raw points for trajectory analysis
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
        
        # Behavioral profile and session data
        self.behavioral_profile = {}
        self.anomaly_scores = {}
        self.risk_score = 0.0
        self.session_id = hashlib.sha256(f"{user_id}_{self.session_start}".encode()).hexdigest()
        self.sessions = self._load_sessions()
        
        # Load historical data if available
        self.historical_data = self._load_historical_data()
        
        # Initialize behavioral baselines
        self.baselines = self._initialize_baselines()
    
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
    
    def compare_with_history(self, current_fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Compare current behavior with historical patterns.
        
        Args:
            current_fingerprint: The current behavioral fingerprint
            
        Returns:
            Dictionary with comparison results and anomaly scores
        """
        fingerprint_file = self.data_dir / f"{self.user_id}_fingerprint.json"
        if not fingerprint_file.exists():
            return {
                'has_history': False,
                'similarity_score': 0.0,
                'anomalies': [],
                'confidence': 0.0
            }
            
        try:
            with open(fingerprint_file, 'r') as f:
                historical_fingerprints = json.load(f)
                
            if not historical_fingerprints:
                return {
                    'has_history': False,
                    'similarity_score': 0.0,
                    'anomalies': [],
                    'confidence': 0.0
                }
                
            # Simple comparison - in practice, use more sophisticated metrics
            current_data = current_fingerprint['data']
            similarities = []
            anomalies = []
            
            for hist_fp in historical_fingerprints[-5:]:  # Compare with last 5 sessions
                hist_data = hist_fp['data']
                
                # Compare typing speed
                curr_speed = current_data['typing_patterns']['avg_speed_wpm']
                hist_speed = hist_data['typing_patterns']['avg_speed_wpm']
                speed_diff = abs(curr_speed - hist_speed) / max(1, hist_speed)
                
                if speed_diff > 0.5:  # More than 50% difference
                    anomalies.append(f"Typing speed anomaly: {curr_speed:.1f} vs {hist_speed:.1f} WPM")
                
                # Compare mouse behavior
                curr_mouse = current_data['mouse_behavior']['avg_speed']
                hist_mouse = hist_data['mouse_behavior']['avg_speed']
                mouse_diff = abs(curr_mouse - hist_mouse) / max(0.1, hist_mouse)
                
                if mouse_diff > 1.0:  # More than 100% difference
                    anomalies.append(f"Mouse speed anomaly: {curr_mouse:.2f} vs {hist_mouse:.2f} px/ms")
                
                # Calculate overall similarity (simple average for demo)
                similarity = 1.0 / (1.0 + speed_diff + mouse_diff)
                similarities.append(similarity)
            
            avg_similarity = float(np.mean(similarities)) if similarities else 0.0
            
            return {
                'has_history': True,
                'similarity_score': avg_similarity,
                'anomalies': anomalies,
                'confidence': min(0.9, len(historical_fingerprints) * 0.1),  # Cap at 0.9
                'sessions_compared': len(historical_fingerprints)
            }
            
        except (json.JSONDecodeError, IOError, KeyError) as e:
            return {
                'has_history': False,
                'error': str(e),
                'similarity_score': 0.0,
                'anomalies': [],
                'confidence': 0.0
            }
    
    def analyze_behavior(self) -> Dict[str, Any]:
        """
        Analyze collected behavioral data and generate a comprehensive risk assessment
        with enhanced features including typing speed analysis, mouse trajectory analysis,
        scroll behavior analysis, and multi-session comparison.
        
        Returns:
            Dictionary containing:
            - session_duration: Duration of the session in seconds
            - inactivity_periods: Analysis of inactivity patterns
            - keystroke_analysis: Detailed keystroke dynamics analysis including typing speed
            - mouse_analysis: Mouse movement and interaction patterns with trajectory analysis
            - scroll_analysis: Scroll behavior patterns
            - form_analysis: Form filling behavior analysis
            - device_analysis: Device fingerprinting data
            - timing_analysis: Detailed timing pattern analysis
            - anomalies: Detected anomalies across all modalities
            - risk_factors: List of identified risk factors
            - overall_risk_score: Composite risk score (0-1)
            - confidence: Confidence in the assessment (0-1)
            - behavioral_fingerprint: Unique fingerprint of user behavior
            - session_comparison: Comparison with historical sessions
        """
        # Initialize analysis structure with enhanced metrics
        analysis = {
            'session_id': self.session_id,
            'session_start': datetime.fromtimestamp(self.session_start).isoformat(),
            'session_duration': time.time() - self.session_start,
            'inactivity_periods': self._analyze_inactivity(),
            'keystroke_analysis': self._analyze_keystrokes(),
            'mouse_analysis': self._analyze_mouse_behavior(),
            'scroll_analysis': self._analyze_scroll_behavior(),
            'form_analysis': self._analyze_form_interaction(),
            'device_analysis': self._analyze_device_data(),
            'timing_analysis': self._analyze_timing_patterns(),
            'anomalies': {},
            'risk_factors': [],
            'overall_risk_score': 0.0,
            'confidence': 0.0,
            'features': {
                'typing_speed_analysis': self._analyze_typing_speed(),
                'mouse_trajectory': self._analyze_mouse_trajectory(),
                'interaction_patterns': self._extract_interaction_pattern()
            }
        }
        
        # Calculate confidence based on data sufficiency
        analysis['confidence'] = self._calculate_confidence(analysis)
        
        # Detect anomalies in each modality with enhanced detection
        keystroke_anomalies = self._detect_keystroke_anomalies(analysis['keystroke_analysis'])
        mouse_anomalies = self._detect_mouse_anomalies(analysis['mouse_analysis'])
        form_anomalies = self._detect_form_anomalies(analysis['form_analysis'])
        timing_anomalies = self._detect_timing_anomalies(analysis['timing_analysis'])
        
        # Collect risk factors with their weights and severities
        risk_factors = []
        
        # Keystroke risk factors (high precision indicators)
        if keystroke_anomalies.get('is_anomalous', False):
            analysis['anomalies']['keystroke'] = keystroke_anomalies
            for reason in keystroke_anomalies.get('reasons', []):
                severity = 0.4  # Base weight for keystroke anomalies
                if 'bot' in reason.lower():
                    severity = 0.7  # Higher severity for bot-like behavior
                risk_factors.append((reason, severity))
        
        # Mouse behavior risk factors
        if mouse_anomalies.get('is_anomalous', False):
            analysis['anomalies']['mouse'] = mouse_anomalies
            for reason in mouse_anomalies.get('reasons', []):
                severity = 0.3  # Base weight for mouse anomalies
                if 'bot' in reason.lower() or 'automation' in reason.lower():
                    severity = 0.6  # Higher severity for automation indicators
                risk_factors.append((reason, severity))
        
        # Form interaction risk factors
        if form_anomalies.get('is_anomalous', False):
            analysis['anomalies']['form'] = form_anomalies
            for reason in form_anomalies.get('reasons', []):
                severity = 0.35  # Base weight for form anomalies
                if 'sensitive' in reason.lower():
                    severity = 0.8  # Highest severity for sensitive field issues
                risk_factors.append((reason, severity))
        
        # Timing pattern risk factors
        if timing_anomalies.get('is_anomalous', False):
            analysis['anomalies']['timing'] = timing_anomalies
            for reason in timing_anomalies.get('reasons', []):
                severity = 0.25  # Base weight for timing anomalies
                if 'mechanical' in reason.lower():
                    severity = 0.6  # Higher severity for mechanical patterns
                risk_factors.append((reason, severity))
        
        # Device risk assessment
        device_risk = self._assess_device_risk(analysis['device_analysis'])
        if device_risk > 0.5:
            risk_factors.append((f'device_risk_{int(device_risk*100)}', device_risk))
        
        # Synthetic identity detection
        synthetic_risk = self._detect_synthetic_identity(analysis)
        if synthetic_risk > 0.5:  # Threshold for synthetic identity risk
            risk_factors.append((f'synthetic_identity_risk_{int(synthetic_risk*100)}', synthetic_risk))
        
        # Calculate overall risk score with confidence adjustment
        if risk_factors:
            # Apply weights based on risk factor type
            weighted_scores = []
            for reason, severity in risk_factors:
                weight = 1.0
                # Adjust weights based on risk factor type
                if 'keystroke' in reason or 'typing' in reason:
                    weight *= 0.8  # Slightly lower weight for keystroke-only indicators
                elif 'mouse' in reason:
                    weight *= 0.7  # Lower weight for mouse-only indicators
                elif 'form' in reason or 'field' in reason:
                    weight *= 0.9  # High weight for form interactions
                elif 'device' in reason or 'synthetic' in reason:
                    weight *= 1.0  # Full weight for device and synthetic identity risks
                    
                weighted_scores.append(severity * weight)
            
            # Calculate base score (weighted average of risk factors)
            base_score = sum(weighted_scores) / len(weighted_scores) if weighted_scores else 0.0
            
            # Adjust score based on confidence (lower confidence reduces the score)
            confidence = analysis['confidence']
            adjusted_score = base_score * (0.5 + 0.5 * confidence)
            
            # Apply non-linear scaling to emphasize higher risks
            analysis['overall_risk_score'] = min(1.0, adjusted_score ** 0.8)
        
        # Generate and add behavioral fingerprint
        fingerprint = self.get_behavioral_fingerprint()
        analysis['behavioral_fingerprint'] = fingerprint
        
        # Compare with historical data
        analysis['session_comparison'] = self.compare_with_history(fingerprint)
        
        # Add historical anomalies if any
        if analysis['session_comparison']['has_history']:
            hist_anomalies = analysis['session_comparison'].get('anomalies', [])
            if hist_anomalies:
                if 'historical' not in analysis['anomalies']:
                    analysis['anomalies']['historical'] = {
                        'is_anomalous': True,
                        'reasons': [],
                        'confidence': analysis['session_comparison']['confidence']
                    }
                analysis['anomalies']['historical']['reasons'].extend(hist_anomalies)
        
        # Update risk score based on historical comparison
        if analysis['session_comparison']['has_history']:
            similarity = analysis['session_comparison']['similarity_score']
            if similarity < 0.5:  # Threshold for significant deviation
                risk_factor = min(1.0, (0.5 - similarity) * 2)  # Scale to 0-1
                analysis['risk_factors'].append(
                    (f'behavioral_deviation_{int(risk_factor*100)}', risk_factor * 0.7)
                )
        
        # Update instance state
        self.risk_score = analysis['overall_risk_score']
        self.behavioral_profile = analysis
        self.anomaly_scores = {k: v.get('anomaly_score', 0) 
                             for k, v in analysis.get('anomalies', {}).items()}
        
        # Save session data
        self._save_session_data(analysis)
        
        return analysis
    
    def _analyze_inactivity(self) -> Dict[str, float]:
        """Analyze inactivity periods during the session with enhanced metrics."""
        now = time.time()
        session_duration = now - self.session_start
        
        # Calculate activity ratio (time spent active vs inactive)
        # This is a simplified version - in practice, track all activity timestamps
        active_time = 0.0
        
        # Estimate active time based on interactions
        key_events = len(self.keystroke_data['timestamps'])
        mouse_events = len(self.mouse_data['movements'])
        total_events = key_events + mouse_events
        
        # Estimate active time (very rough estimate)
        if total_events > 0:
            # Assume each event takes some time (key press, mouse move, etc.)
            # This is a very rough estimate and should be replaced with actual timing data
            avg_event_duration = 0.05  # 50ms per event
            active_time = min(session_duration, total_events * avg_event_duration)
        
        activity_ratio = active_time / session_duration if session_duration > 0 else 0.0
        
        # Calculate burstiness (how clustered the activity is)
        if len(self.keystroke_data['timestamps']) > 1:
            key_intervals = np.diff(sorted(self.keystroke_data['timestamps']))
            if len(key_intervals) > 0:
                burstiness = (np.std(key_intervals) - np.mean(key_intervals)) / (np.std(key_intervals) + np.mean(key_intervals) + 1e-6)
            else:
                burstiness = 0.0
        else:
            burstiness = 0.0
        
        # Check for bot-like behavior (unnatural activity patterns)
        is_anomalous = False
        anomalies = []
        
        # Check for too consistent timing (metronome effect)
        if len(self.keystroke_data['intervals']) > 5:
            intervals = np.array(self.keystroke_data['intervals'])
            cv = np.std(intervals) / (np.mean(intervals) + 1e-6)
            if cv < 0.1:  # Very consistent timing
                is_anomalous = True
                anomalies.append('unnaturally_consistent_timing')
        
        # Check for bursty behavior (common in automation)
        if burstiness > 0.7 and total_events > 20:
            is_anomalous = True
            anomalies.append('bursty_activity_pattern')
        
        return {
            'total_session_duration': session_duration,
            'active_time': active_time,
            'inactive_time': max(0, session_duration - active_time),
            'activity_ratio': activity_ratio,
            'last_activity_seconds_ago': now - self.last_activity,
            'events_per_minute': total_events / (session_duration / 60) if session_duration > 0 else 0,
            'burstiness': burstiness,
            'is_anomalous': is_anomalous,
            'anomalies': anomalies,
            'confidence': min(0.9, total_events / 100)  # Confidence increases with more data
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

def _calculate_confidence(self, analysis: Dict) -> float:
    """Calculate confidence score based on data sufficiency."""
    confidence_factors = []
    
    # Keystroke data confidence
    if analysis.get('keystroke_analysis', {}).get('total_keystrokes', 0) >= 10:
        confidence_factors.append(0.8)
    elif analysis.get('keystroke_analysis', {}).get('total_keystrokes', 0) >= 5:
        confidence_factors.append(0.5)
    
    # Mouse data confidence
    if analysis.get('mouse_analysis', {}).get('total_distance', 0) > 100:
        confidence_factors.append(0.7)
    
    # Form interaction confidence
    if analysis.get('form_analysis', {}).get('total_fields', 0) >= 3:
        confidence_factors.append(0.6)
    
    # Session duration confidence
    if analysis['session_duration'] > 30:  # At least 30 seconds
        confidence_factors.append(min(1.0, analysis['session_duration'] / 120))
    
    return sum(confidence_factors) / max(1, len(confidence_factors)) if confidence_factors else 0.3

def _analyze_typing_speed(self) -> Dict[str, Any]:
        """Analyze typing speed and patterns.
        
        Returns:
            Dictionary containing typing speed metrics:
            - wpm: Words per minute
            - error_rate: Percentage of backspaces relative to total keystrokes
            - burstiness: Measure of how bursty the typing is (0-1)
            - rhythm_score: Consistency of typing rhythm (0-1)
        """
        if not self.keystroke_data['timestamps'] or len(self.keystroke_data['timestamps']) < 2:
            return {
                'wpm': 0.0,
                'error_rate': 0.0,
                'burstiness': 0.0,
                'rhythm_score': 0.0,
                'confidence': 0.0
            }
            
        # Calculate WPM (5 characters = 1 word)
        total_chars = len([t for t in self.keystroke_data['key_codes'] 
                          if t not in ['Backspace', 'Shift', 'Control', 'Alt', 'Meta', 'CapsLock']])
        total_time_minutes = (self.keystroke_data['timestamps'][-1] - self.keystroke_data['timestamps'][0]) / 60
        wpm = (total_chars / 5) / total_time_minutes if total_time_minutes > 0 else 0
        
        # Calculate error rate (backspaces / total keystrokes)
        backspace_count = sum(1 for k in self.keystroke_data['key_codes'] if k == 'Backspace')
        error_rate = backspace_count / len(self.keystroke_data['key_codes']) if self.keystroke_data['key_codes'] else 0
        
        # Calculate burstiness (how clustered the typing is)
        intervals = np.diff(sorted(self.keystroke_data['timestamps']))
        if len(intervals) > 1:
            mean_interval = np.mean(intervals)
            std_interval = np.std(intervals)
            burstiness = (std_interval - mean_interval) / (std_interval + mean_interval) if (std_interval + mean_interval) > 0 else 0
        else:
            burstiness = 0.0
        
        # Calculate rhythm score (consistency of typing intervals)
        if len(intervals) > 2:
            # Calculate coefficient of variation of intervals
            cv = np.std(intervals) / np.mean(intervals) if np.mean(intervals) > 0 else 0
            # Invert so higher is more consistent (human-like)
            rhythm_score = 1.0 / (1.0 + cv) if cv > 0 else 1.0
        else:
            rhythm_score = 0.0
        
        # Calculate confidence based on data sufficiency
        confidence = min(1.0, len(self.keystroke_data['timestamps']) / 20)  # More keystrokes = higher confidence
        
        return {
            'wpm': float(wpm),
            'error_rate': float(error_rate),
            'burstiness': float(burstiness),
            'rhythm_score': float(rhythm_score),
            'confidence': float(confidence)
        }

def _analyze_timing_patterns(self) -> Dict:
    """Analyze timing patterns in user interactions."""
    timing = {
        'keystroke_timing': {},
        'mouse_timing': {},
        'form_timing': {}
    }
    
    # Keystroke timing analysis
    if self.keystroke_data['timestamps']:
        intervals = np.diff(sorted(self.keystroke_data['timestamps']))
        if len(intervals) > 0:
            timing['keystroke_timing'] = {
                'mean_interval': float(np.mean(intervals)),
                'std_interval': float(np.std(intervals)) if len(intervals) > 1 else 0,
                'is_mechanical': float(np.std(intervals) < 0.02)  # Very consistent timing
            }
    
    # Mouse timing analysis
    if self.mouse_data['movements']:
        movement_times = [m[2] for m in self.mouse_data['movements']]
        if len(movement_times) > 1:
            timing['mouse_timing'] = {
                'movement_rate': len(movement_times) / (max(movement_times) - min(movement_times)) if len(movement_times) > 1 else 0
            }
    
    return timing

def _detect_timing_anomalies(self, timing: Dict) -> Dict:
    """Detect anomalies in timing patterns."""
    anomalies = []
    
    # Check for mechanical timing patterns
    if timing.get('keystroke_timing', {}).get('is_mechanical', False):
        anomalies.append('mechanical_typing_pattern')
    
    # Check for unnaturally fast form completion
    form_analysis = getattr(self, 'form_analysis', {})
    if form_analysis and form_analysis.get('total_fields', 0) > 0:
        avg_time_per_field = form_analysis.get('total_time', 0) / form_analysis['total_fields']
        if avg_time_per_field < 0.5:  # Less than 500ms per field
            anomalies.append('rapid_form_completion')
    
    return {
        'is_anomalous': len(anomalies) > 0,
        'reasons': anomalies,
        'anomaly_score': min(1.0, len(anomalies) * 0.4)
    }

def _detect_synthetic_identity(self, analysis: Dict) -> float:
    """Detect potential synthetic identity patterns."""
    risk_score = 0.0
    
    # Check for copy-paste behavior in form fields
    if analysis.get('form_analysis', {}).get('copy_paste_events', 0) > 2:
        risk_score += 0.3
    
    # Check for device inconsistencies
    device = analysis.get('device_analysis', {})
    if device.get('browser') and device.get('os'):
        browser = device['browser'].lower()
        os_name = device['os'].lower()
        
        # Check for mismatched browser/OS combinations
        if ('chrome' in browser and 'windows' not in os_name and 
            'mac' not in os_name and 'linux' not in os_name):
            risk_score += 0.5
    
    # Check for headless browser indicators
    if any([
        'headless' in device.get('user_agent', '').lower(),
        'phantom' in device.get('user_agent', '').lower(),
        device.get('webgl_vendor') == 'Google Inc.' and 
        device.get('webgl_renderer') == 'Google SwiftShader'
    ]):
        risk_score = max(risk_score, 0.8)  # High confidence for headless browsers
    
    return min(1.0, risk_score)