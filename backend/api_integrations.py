import requests
from config import config

class ExternalAPI:
    @staticmethod
    def get_weather(lat, lon):
        """Fetch weather data from OpenWeatherMap API"""
        if not config.OPENWEATHER_API_KEY:
            print("Warning: No OpenWeatherMap API key found")
            return {'temperature': 25.0, 'humidity': 50.0, 'rainfall': 0.0}
        
        url = 'http://api.openweathermap.org/data/2.5/weather'
        params = {
            'lat': lat,
            'lon': lon,
            'appid': config.OPENWEATHER_API_KEY,
            'units': 'metric'
        }
        
        try:
            resp = requests.get(url, params=params, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            
            # Safe extraction with fallbacks
            temperature = data.get('main', {}).get('temp', 25.0)
            humidity = data.get('main', {}).get('humidity', 50.0)
            rainfall = data.get('rain', {}).get('1h', 0.0)
            
            print(f"Weather data fetched: temp={temperature}, humidity={humidity}")
            return {
                'temperature': temperature,
                'humidity': humidity,
                'rainfall': rainfall
            }
        except Exception as e:
            print(f"Weather API error: {e}")
            return {'temperature': 25.0, 'humidity': 50.0, 'rainfall': 0.0}

    @staticmethod
    def get_soil(lat, lon):
        """Fetch soil data from SoilGrids API"""
        try:
            url = f"https://rest.isric.org/soilgrids/v2.0/properties/query"
            params = {
                'lon': lon,
                'lat': lat,
                'property': 'phh2o',
                'depth': '0-5cm',
                'value': 'mean'
            }
            
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            
            # Extract pH value and convert from centigrade to actual pH
            ph_value = data['properties']['layers'][0]['depths'][0]['values']['mean'] / 10.0
            print(f"Soil pH fetched: {ph_value}")
            
            return {'ph': ph_value}
        except Exception as e:
            print(f"Soil API error: {e}")
            return {'ph': 6.5}  # Default neutral pH
