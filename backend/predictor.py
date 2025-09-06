import pandas as pd
import numpy as np
import joblib
import os
from data_processor import DataProcessor
from api_integrations import ExternalAPI
from config import config

class CropPredictor:
    def __init__(self):
        """Initialize predictor with trained model and preprocessors"""
        try:
            self.model = joblib.load(os.path.join(config.MODEL_PATH, 'crop_model.pkl'))
            self.dp = DataProcessor()
            self.dp.scaler = joblib.load(os.path.join(config.MODEL_PATH, 'scaler.pkl'))
            self.dp.encoder = joblib.load(os.path.join(config.MODEL_PATH, 'label_encoder.pkl'))
            print("Model and preprocessors loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise

    def validate_input(self, user_input):
        """Validate user input against expected ranges"""
        errors = []
        for field, (min_val, max_val) in config.INPUT_RANGES.items():
            if field in user_input and user_input[field] is not None:
                value = user_input[field]
                if not (min_val <= value <= max_val):
                    errors.append(f"{field} must be between {min_val} and {max_val}")
        return errors

    def predict(self, user_input):
        """Make crop recommendations based on user input"""
        data = user_input.copy()
        lat = data.pop('latitude', None)
        lon = data.pop('longitude', None)
        
        print(f"Received input: {user_input}")
        
        # Fetch external data if coordinates provided
        if lat is not None and lon is not None:
            print(f"Fetching external data for coordinates: {lat}, {lon}")
            weather_data = ExternalAPI.get_weather(lat, lon)
            soil_data = ExternalAPI.get_soil(lat, lon)
            
            # Update data with external sources
            data.update(weather_data)
            data.update(soil_data)
            print(f"Data after external APIs: {data}")
        
        # Fill missing values with defaults (middle of range)
        for field, (min_val, max_val) in config.INPUT_RANGES.items():
            if field not in data or data[field] is None:
                data[field] = (min_val + max_val) / 2
                print(f"Using default value for {field}: {data[field]}")
        
        # Create DataFrame and make prediction
        df = pd.DataFrame([data])
        X_processed = self.dp.transform(df)
        
        # Get prediction probabilities
        probabilities = self.model.predict_proba(X_processed)[0]
        
        # Get top 3 recommendations
        top_indices = np.argsort(probabilities)[::-1][:3]
        
        recommendations = []
        for idx in top_indices:
            crop_name = self.dp.encoder.inverse_transform([idx])[0]
            confidence = float(probabilities[idx])
            recommendations.append({
                'crop': crop_name,
                'confidence': round(confidence, 4)
            })
        
        print(f"Generated recommendations: {recommendations}")
        return recommendations
