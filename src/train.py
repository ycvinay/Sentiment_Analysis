import os
import joblib
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from src.data_loader import load_data, split_data
from src.preprocessing import preprocess_text
from src.model import build_model

def train(data_path, model_save_path, text_col='text', label_col='label'):
    """
    Main training function.
    
    Args:
        data_path (str): Path to the training CSV.
        model_save_path (str): Path to save the trained model.
        text_col (str): Name of text column.
        label_col (str): Name of label column.
    """
    print(f"Loading data from {data_path}...")
    try:
        df = load_data(data_path, text_col=text_col, label_col=label_col)
    except Exception as e:
        print(f"Failed to load data: {e}")
        return

    print("Preprocessing text (this may take a while)...")
    # Apply preprocessing to the text column
    df['clean_text'] = df[text_col].apply(preprocess_text)
    
    # Remove empty strings after preprocessing
    df = df[df['clean_text'].str.strip().astype(bool)]
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df, text_col='clean_text', label_col=label_col)
    
    print("Building model...")
    model = build_model()
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"Saving model to {model_save_path}...")
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(model, model_save_path)
    print("Done!")

if __name__ == "__main__":
    # Example usage for testing
    # train('data/reviews.csv', 'models/sentiment_model.pkl')
    pass
