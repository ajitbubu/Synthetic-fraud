# backend/generate_training_data.py
import os
import json
import random
from datetime import datetime, timedelta
import numpy as np

def generate_normal_behavior(session_id, num_events=100):
    """Generate normal user behavior data."""
    events = []
    timestamp = datetime.utcnow() - timedelta(minutes=30)
    
    # Generate mouse movements
    x, y = random.randint(0, 1920), random.randint(0, 1080)
    for _ in range(num_events // 2):
        x += random.randint(-20, 20)
        y += random.randint(-20, 20)
        x = max(0, min(1920, x))
        y = max(0, min(1080, y))
        
        timestamp += timedelta(seconds=random.uniform(0.1, 2.0))
        events.append({
            'type': 'mousemove',
            'x': x,
            'y': y,
            'timestamp': timestamp.isoformat()
        })
    
    # Generate some clicks
    for _ in range(num_events // 10):
        timestamp += timedelta(seconds=random.uniform(0.5, 3.0))
        events.append({
            'type': 'click',
            'x': random.randint(0, 1920),
            'y': random.randint(0, 1080),
            'button': 'left',
            'timestamp': timestamp.isoformat()
        })
    
    # Generate some form interactions
    for i in range(5):
        timestamp += timedelta(seconds=random.uniform(0.5, 2.0))
        events.append({
            'type': 'input',
            'target': {
                'tagName': 'INPUT',
                'type': 'text',
                'name': f'field_{i}',
                'value': 'user@example.com' if i == 0 else 'Test User' if i == 1 else 'Test123!'
            },
            'timestamp': timestamp.isoformat()
        })
    
    return {
        'session_id': session_id,
        'device_id': f'device_{random.randint(1000, 9999)}',
        'user_id': f'user_{random.randint(1, 1000)}',
        'start_time': (timestamp - timedelta(minutes=30)).isoformat(),
        'last_activity': timestamp.isoformat(),
        'events': events,
        'risk_score': random.uniform(0, 0.2)  # Low risk for normal behavior
    }

def generate_fraudulent_behavior(session_id, num_events=100):
    """Generate fraudulent user behavior data."""
    events = []
    timestamp = datetime.utcnow() - timedelta(minutes=30)
    
    # Generate rapid, jerky mouse movements
    x, y = random.randint(0, 1920), random.randint(0, 1080)
    for _ in range(num_events // 2):
        x += random.randint(-50, 50)  # Larger jumps
        y += random.randint(-50, 50)
        x = max(0, min(1920, x))
        y = max(0, min(1080, y))
        
        timestamp += timedelta(seconds=random.uniform(0.01, 0.1))  # Very fast
        events.append({
            'type': 'mousemove',
            'x': x,
            'y': y,
            'timestamp': timestamp.isoformat()
        })
    
    # Generate rapid form filling
    fields = ['username', 'email', 'password', 'credit_card', 'cvv']
    for i, field in enumerate(fields):
        timestamp += timedelta(seconds=random.uniform(0.01, 0.1))  # Very fast
        events.append({
            'type': 'input',
            'target': {
                'tagName': 'INPUT',
                'type': 'text' if field != 'password' else 'password',
                'name': field,
                'value': 'x' * 10  # Random data
            },
            'timestamp': timestamp.isoformat()
        })
    
    return {
        'session_id': session_id,
        'device_id': f'device_{random.randint(1000, 9999)}',
        'user_id': f'attacker_{random.randint(1, 100)}',
        'start_time': (timestamp - timedelta(minutes=5)).isoformat(),  # Shorter session
        'last_activity': timestamp.isoformat(),
        'events': events,
        'risk_score': random.uniform(0.7, 1.0)  # High risk for fraud
    }

def generate_training_data(num_normal=100, num_fraud=100, output_dir='data/behavioral'):
    """Generate training data for the fraud detection model."""
    os.makedirs(os.path.join(output_dir, 'normal'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'fraudulent'), exist_ok=True)
    
    # Generate normal behavior
    for i in range(num_normal):
        data = generate_normal_behavior(f'normal_{i}')
        with open(os.path.join(output_dir, 'normal', f'session_{i}.json'), 'w') as f:
            json.dump(data, f, indent=2)
    
    # Generate fraudulent behavior
    for i in range(num_fraud):
        data = generate_fraudulent_behavior(f'fraud_{i}')
        with open(os.path.join(output_dir, 'fraudulent', f'session_{i}.json'), 'w') as f:
            json.dump(data, f, indent=2)

if __name__ == "__main__":
    print("Generating training data...")
    generate_training_data(num_normal=200, num_fraud=50)
    print("Training data generated in data/behavioral/")