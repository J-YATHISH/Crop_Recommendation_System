import pandas as pd
import os

def clean_label(label):
    """Clean corrupted crop labels"""
    known_crops = [
        'rice', 'wheat', 'maize', 'cotton', 'sugarcane',
        'pulses', 'groundnut', 'banana', 'coffee', 'grapes',
        'coconut', 'jute', 'orange', 'papaya', 'pomegranate',
        'watermelon', 'muskmelon', 'apple', 'mango', 'kidneybeans',
        'pigeonpeas', 'mothbeans', 'mungbean', 'blackgram', 'lentil',
        'chickpea'
    ]
    
    if isinstance(label, str):
        label_lower = label.lower().strip()
        for crop in known_crops:
            if crop in label_lower:
                return crop
    return label

def validate_and_clean(data_path='data/croprecommendation.csv'):
    """Validate and clean the dataset"""
    print(f"Loading dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        print(f"Error: Dataset file not found at {data_path}")
        return False
    
    df = pd.read_csv(data_path)
    print(f"Initial dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Convert numeric columns
    numeric_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Clean label column
    df['label'] = df['label'].apply(clean_label)
    
    # Remove rows with missing critical data
    before_clean = len(df)
    df = df.dropna(subset=numeric_cols + ['label'])
    after_clean = len(df)
    
    print(f"Removed {before_clean - after_clean} rows with missing data")
    
    # Remove duplicates
    before_dedup = len(df)
    df = df.drop_duplicates()
    after_dedup = len(df)
    
    print(f"Removed {before_dedup - after_dedup} duplicate rows")
    print(f"Final dataset shape: {df.shape}")
    print(f"Unique crops: {df['label'].nunique()}")
    print("Crop distribution:")
    print(df['label'].value_counts().head(10))
    
    # Save cleaned dataset
    cleaned_path = 'data/cleaned_croprecommendation.csv'
    df.to_csv(cleaned_path, index=False)
    print(f"Cleaned dataset saved to: {cleaned_path}")
    
    return True

if __name__ == "__main__":
    validate_and_clean()
