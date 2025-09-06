from flask import Flask, request, jsonify
from flask_cors import CORS
from predictor import CropPredictor
import os

app = Flask(__name__)
CORS(app)

# Initialize predictor
try:
    predictor = CropPredictor()
    print("✅ Predictor initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize predictor: {e}")
    predictor = None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None
    })

@app.route('/predict', methods=['POST'])
def predict_crop():
    """Predict crop recommendations"""
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Please train the model first.'
        }), 500
    
    try:
        data = request.get_json() or {}
        print(f"Received prediction request: {data}")
        
        # Validate input
        errors = predictor.validate_input(data)
        if errors:
            return jsonify({
                'success': False,
                'errors': errors
            }), 400
        
        # Get predictions
        recommendations = predictor.predict(data)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'input_data': data
        })
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/crops', methods=['GET'])
def get_crops():
    """Get list of all supported crops"""
    if predictor is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded'
        }), 500
    
    try:
        crops = predictor.dp.encoder.classes_.tolist()
        return jsonify({
            'success': True,
            'crops': sorted(crops),
            'total_crops': len(crops)
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/crop-info/<crop_name>', methods=['GET'])
def get_crop_info(crop_name):
    """Get information about a specific crop"""
    # This is a placeholder - you can expand with actual crop information
    crop_info = {
        'rice': 'Rice is a staple crop requiring high water availability and warm climate.',
        'wheat': 'Wheat is a cereal grain grown in temperate regions with moderate rainfall.',
        'maize': 'Maize (corn) is a versatile crop that grows well in warm climates.',
        'cotton': 'Cotton requires warm climate and adequate water for fiber production.'
    }
    
    info = crop_info.get(crop_name.lower(), f"Information about {crop_name} is not available.")
    
    return jsonify({
        'success': True,
        'crop': crop_name,
        'info': info
    })

if __name__ == '__main__':
    print("🚀 Starting Crop Recommendation API Server...")
    print("📍 Server will be available at: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
