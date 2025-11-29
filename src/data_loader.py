import pandas as pd
from sklearn.model_selection import train_test_split
import os

def load_data(filepath, text_col='text', label_col='label'):
    """
    Loads data from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file.
        text_col (str): Name of the column containing text.
        label_col (str): Name of the column containing labels.
        
    Returns:
        pd.DataFrame: Loaded dataframe with necessary columns.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {e}")
        
    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(f"Columns '{text_col}' and '{label_col}' must exist in the dataset. Found: {df.columns.tolist()}")
    
    # Drop rows with missing values in critical columns
    df = df.dropna(subset=[text_col, label_col])
    
    return df[[text_col, label_col]]

def split_data(df, text_col='text', label_col='label', test_size=0.2, random_state=42):
    """
    Splits data into training and testing sets.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        text_col (str): Name of the text column.
        label_col (str): Name of the label column.
        test_size (float): Proportion of the dataset to include in the test split.
        random_state (int): Random seed.
        
    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    X = df[text_col]
    y = df[label_col]
    
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
