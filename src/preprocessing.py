import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK resources are downloaded
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

def preprocess_text(text):
    """
    Preprocesses input text for sentiment analysis.
    
    Steps:
    1. Lowercase
    2. Remove URLs, mentions, hashtags, and special characters
    3. Tokenize and remove stopwords
    4. Lemmatize
    
    Args:
        text (str): Raw input text.
        
    Returns:
        str: Cleaned and processed text.
    """
    if not isinstance(text, str):
        return ""
        
    # 1. Lowercase
    text = text.lower()
    
    # 2. Cleaning
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove mentions and hashtags
    text = re.sub(r'\@\w+|\#', '', text)
    # Remove punctuation and numbers (keep only letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 3. Tokenization & Stopwords
    stop_words = set(stopwords.words('english'))
    # Remove negation words from stopwords so they are preserved
    stop_words.difference_update({"not", "no", "nor"})
    words = text.split()
    
    # 4. Lemmatization
    lemmatizer = WordNetLemmatizer()
    cleaned_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    return " ".join(cleaned_words)
