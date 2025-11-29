import os
import sys
import pytest
import pandas as pd
from src.preprocessing import preprocess_text
from src.data_loader import load_data, split_data
from src.model import build_model
from src.predict import predict
import joblib

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def test_preprocess_text():
    assert preprocess_text("I LOVE this!") == "love"
    assert preprocess_text("http://example.com check this out") == "check"
    assert preprocess_text("") == ""

def test_negation_handling():
    # Ensure negation words are preserved
    processed = preprocess_text("I do not like this")
    assert "not" in processed
    assert "like" in processed

def test_load_data(tmp_path):
    # Create a temporary CSV file
    df = pd.DataFrame({'text': ['good', 'bad'], 'label': ['pos', 'neg']})
    csv_path = tmp_path / "test_data.csv"
    df.to_csv(csv_path, index=False)
    
    loaded_df = load_data(str(csv_path))
    assert len(loaded_df) == 2
    assert list(loaded_df.columns) == ['text', 'label']

def test_model_training_and_prediction(tmp_path):
    # 1. Create dummy data
    df = pd.DataFrame({
        'text': ['I love this', 'I hate this', 'This is great', 'This is terrible'],
        'label': ['positive', 'negative', 'positive', 'negative']
    })
    
    # 2. Preprocess
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # 3. Train
    model = build_model()
    model.fit(df['clean_text'], df['label'])
    
    # 4. Save model
    model_path = tmp_path / "test_model.pkl"
    joblib.dump(model, model_path)
    
    # 5. Predict
    result = predict("I love this", str(model_path))
    assert result['sentiment'] == 'positive'
    assert 'confidence' in result
