import joblib
import os
from src.preprocessing import preprocess_text

def predict(text, model_path):
    """
    Predicts sentiment for a given text.
    
    Args:
        text (str): Input text.
        model_path (str): Path to the trained model.
        
    Returns:
        dict: Prediction result containing label and confidence.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
    
    # Load model
    model = joblib.load(model_path)
    
    # Preprocess
    clean_text = preprocess_text(text)
    
    if not clean_text.strip():
        return {"error": "Input text is empty after preprocessing."}
    
    # Predict
    prediction = model.predict([clean_text])[0]
    probabilities = model.predict_proba([clean_text])[0]
    
    # Get confidence score (max probability)
    confidence = max(probabilities)
    
    return {
        "text": text,
        "sentiment": prediction,
        "confidence": float(confidence)
    }

if __name__ == "__main__":
    # Example usage
    # print(predict("I love this!", "models/sentiment_model.pkl"))
    pass
