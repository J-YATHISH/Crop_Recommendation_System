import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
        self.features = [
            'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
            'NPK_ratio', 'temp_humidity_interaction', 'soil_fertility_index'
        ]

    def create_features(self, df):
        """Create additional engineered features"""
        df = df.copy()
        df['NPK_ratio'] = df['N'] / (df['P'] + df['K'] + 1)
        df['temp_humidity_interaction'] = df['temperature'] * df['humidity']
        df['soil_fertility_index'] = (df['N'] + df['P'] + df['K']) / 3
        return df

    def fit_transform(self, df):
        """Fit and transform training data"""
        df = self.create_features(df)
        X = df[self.features].fillna(df[self.features].mean())
        y = self.encoder.fit_transform(df['label'])
        X_scaled = self.scaler.fit_transform(X)
        
        # Save preprocessors
        os.makedirs('models', exist_ok=True)
        joblib.dump(self.scaler, 'models/scaler.pkl')
        joblib.dump(self.encoder, 'models/label_encoder.pkl')
        
        return X_scaled, y

    def transform(self, df):
        """Transform new data using fitted preprocessors"""
        df = self.create_features(df)
        X = df[self.features].fillna(df[self.features].mean())
        return self.scaler.transform(X)
