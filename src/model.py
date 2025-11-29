from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def build_model():
    """
    Builds a scikit-learn pipeline for sentiment analysis.
    
    Pipeline steps:
    1. TfidfVectorizer: Converts text to TF-IDF features.
       - ngram_range=(1, 2): Uses unigrams and bigrams.
       - max_features=10000: Limits vocabulary size for efficiency.
    2. LogisticRegression: Classifier.
       - solver='liblinear': Good for small datasets and binary classification.
       
    Returns:
        sklearn.pipeline.Pipeline: Configured model pipeline.
    """
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 3), max_features=10000)),
        ('clf', LogisticRegression(solver='liblinear', random_state=42))
    ])
    
    return pipeline
