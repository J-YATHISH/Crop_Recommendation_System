import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
from data_processor import DataProcessor

def train_model(data_path='data/cleaned_croprecommendation.csv', model_dir='models'):
    """Train and save the crop recommendation model"""
    
    print("Starting model training...")
    
    # Check if cleaned data exists
    if not os.path.exists(data_path):
        print(f"Cleaned dataset not found at {data_path}")
        print("Please run validate_dataset.py first")
        return False
    
    # Load cleaned dataset
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Fit and transform data
    X_scaled, y_encoded = processor.fit_transform(df)
    print(f"Features shape: {X_scaled.shape}")
    print(f"Number of crop classes: {len(processor.encoder.classes_)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, 
        stratify=y_encoded
    )
    
    # Train Random Forest model
    print("Training Random Forest classifier...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2
    )
    
    rf_model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Training Complete!")
    print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Save model
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'crop_model.pkl')
    joblib.dump(rf_model, model_path)
    
    print(f"Model saved to: {model_path}")
    print(f"Scaler saved to: models/scaler.pkl")
    print(f"Label encoder saved to: models/label_encoder.pkl")
    
    # Print feature importance
    feature_names = processor.features
    importance = rf_model.feature_importances_
    feature_importance = sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)
    
    print("\nTop 5 Most Important Features:")
    for feature, importance in feature_importance[:5]:
        print(f"  {feature}: {importance:.4f}")
    
    return True

if __name__ == "__main__":
    train_model()
