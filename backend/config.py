import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY')
    SOILGRIDS_API_URL = os.getenv('SOILGRIDS_API_URL')
    MODEL_PATH = os.getenv('MODEL_PATH', 'models/')
    
    # Input validation ranges
    INPUT_RANGES = {
        'N': (0, 200), 'P': (0, 100), 'K': (0, 100),
        'temperature': (-10, 50), 'humidity': (0, 100),
        'ph': (0, 14), 'rainfall': (0, 500)
    }
    
    FEATURE_COLUMNS = [
        'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall',
        'NPK_ratio', 'temp_humidity_interaction', 'soil_fertility_index'
    ]

config = Config()
