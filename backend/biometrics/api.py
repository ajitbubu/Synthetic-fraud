# backend/biometrics/api.py
from flask import Blueprint, request, jsonify, current_app
from datetime import datetime
import json
import hashlib
import os
from ..biometrics.behavioral import BehavioralBiometrics
from ..biometrics.device_fingerprint import DeviceFingerprinter, generate_device_id
from .models import FraudDetectionModel

bp = Blueprint('biometrics', __name__, url_prefix='/api/biometrics')
fraud_model = FraudDetectionModel()

# In-memory storage (replace with a database in production)
behavioral_profiles = {}
device_fingerprints = {}

@bp.route('/track', methods=['POST'])
def track_behavior():
    """Endpoint to receive behavioral tracking data from the client."""
    try:
        data = request.get_json()
        
        if not data or 'events' not in data:
            return jsonify({'error': 'No events data provided'}), 400
        
        events = data['events']
        session_id = data.get('sessionId')
        device_id = data.get('deviceId')
        user_id = data.get('userId')
        device_data = data.get('deviceData', {})
        
        if not all([session_id, device_id]):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Process each event
        for event in events:
            event_type = event.get('type')
            timestamp = event.get('timestamp', datetime.utcnow().isoformat())
            
            # Store or update behavioral profile
            if session_id not in behavioral_profiles:
                behavioral_profiles[session_id] = {
                    'session_id': session_id,
                    'device_id': device_id,
                    'user_id': user_id,
                    'start_time': timestamp,
                    'last_activity': timestamp,
                    'events': [],
                    'risk_score': 0.0,
                    'anomalies': []
                }
            
            # Update session info
            behavioral_profiles[session_id]['last_activity'] = timestamp
            behavioral_profiles[session_id]['events'].append(event)
            
            # Simple anomaly detection
            if event_type == 'click' and event.get('target', {}).get('isContentEditable'):
                behavioral_profiles[session_id]['anomalies'].append({
                    'type': 'suspicious_click',
                    'timestamp': timestamp,
                    'details': 'Content editable area clicked'
                })
                behavioral_profiles[session_id]['risk_score'] = min(
                    1.0, behavioral_profiles[session_id]['risk_score'] + 0.1
                )
        
        # Check for fraud using ML model
        try:
            prediction, confidence = fraud_model.predict(
                behavioral_profiles[session_id],
                device_data
            )
            
            behavioral_profiles[session_id]['fraud_prediction'] = bool(prediction)
            behavioral_profiles[session_id]['fraud_confidence'] = confidence
            
            # Update risk score based on ML prediction
            if prediction:
                behavioral_profiles[session_id]['risk_score'] = max(
                    behavioral_profiles[session_id]['risk_score'],
                    confidence
                )
                
        except Exception as e:
            current_app.logger.error(f"Error in fraud prediction: {str(e)}")
        
        return jsonify({
            'status': 'success', 
            'session_id': session_id,
            'risk_score': behavioral_profiles[session_id]['risk_score'],
            'fraud_predicted': behavioral_profiles[session_id].get('fraud_prediction', False),
            'fraud_confidence': behavioral_profiles[session_id].get('fraud_confidence', 0.0)
        })
    
    except Exception as e:
        current_app.logger.error(f"Error processing behavioral data: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@bp.route('/fingerprint', methods=['POST'])
def process_fingerprint():
    """Endpoint to process device fingerprint data."""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No fingerprint data provided'}), 400
        
        # Generate or get device ID
        device_id = data.get('deviceId') or generate_device_id()
        fingerprint_data = data.get('fingerprint', {})
        
        # Create or update device fingerprint
        device_fingerprints[device_id] = {
            'last_seen': datetime.utcnow().isoformat(),
            'fingerprint': fingerprint_data,
            'risk_score': 0.0,
            'flags': []
        }
        
        # Simple risk assessment (expand this in production)
        if fingerprint_data.get('browser', {}).get('is_headless', False):
            device_fingerprints[device_id]['flags'].append('headless_browser')
            device_fingerprints[device_id]['risk_score'] = 0.7
        
        if fingerprint_data.get('network', {}).get('is_vpn', False):
            device_fingerprints[device_id]['flags'].append('vpn_detected')
            device_fingerprints[device_id]['risk_score'] = max(
                device_fingerprints[device_id]['risk_score'], 0.5
            )
        
        return jsonify({
            'status': 'success',
            'device_id': device_id,
            'risk_score': device_fingerprints[device_id]['risk_score']
        })
    
    except Exception as e:
        current_app.logger.error(f"Error processing fingerprint: {str(e)}")
        return jsonify({'error': 'Internal server error'}), 500

@bp.route('/session/<session_id>', methods=['GET'])
def get_session(session_id):
    """Get session information and risk assessment."""
    if session_id not in behavioral_profiles:
        return jsonify({'error': 'Session not found'}), 404
    
    return jsonify(behavioral_profiles[session_id])

@bp.route('/device/<device_id>', methods=['GET'])
def get_device(device_id):
    """Get device information and risk assessment."""
    if device_id not in device_fingerprints:
        return jsonify({'error': 'Device not found'}), 404
    
    return jsonify(device_fingerprints[device_id])

def init_app(app):
    """Register the blueprint with the Flask application."""
    app.register_blueprint(bp)