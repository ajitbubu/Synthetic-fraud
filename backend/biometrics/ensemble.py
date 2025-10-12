# backend/biometrics/ensemble.py
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import VotingClassifier
import numpy as np

class FraudEnsemble:
    def __init__(self, weights=None):
        # Updated weights to match paper's recommendations: 70% XGB, 20% LGB, 10% NN
        self.weights = weights or [0.7, 0.2, 0.1]
        
        # Initialize all models with optimized hyperparameters
        self.models = {
            'xgb': XGBClassifier(
                n_estimators=500,
                max_depth=9,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=6,
                gamma=0.3,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            ),
            'lgb': LGBMClassifier(
                n_estimators=500,
                max_depth=9,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=6,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            ),
            'nn': Sequential([
                Dense(256, activation='relu', input_shape=(None,)),
                Dropout(0.5),
                Dense(128, activation='relu'),
                Dropout(0.3),
                Dense(1, activation='sigmoid')
            ])
        }
        
        # Compile the neural network
        self.models['nn'].compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        self.ensemble = None
        
    def fit(self, X, y):
        # Train individual models
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X, y)
            
        # Create weighted ensemble
        self.ensemble = VotingClassifier(
            estimators=[(name, model) for name, model in self.models.items()],
            voting='soft',
            weights=self.weights
        )
        self.ensemble.fit(X, y)
        
    def predict_proba(self, X):
        if self.ensemble is None:
            raise ValueError("Model not trained")
        return self.ensemble.predict_proba(X)