# Sentiment Analysis Project

This project implements a sentiment analysis model using scikit-learn.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Download NLTK data (automatically handled in code, but good to know):
    - stopwords
    - wordnet
    - omw-1.4

## Usage

### Training

To train the model, use the `train` command. You need a CSV file with text and label columns.

```bash
python main.py train --data data/reviews.csv --model models/sentiment_model.pkl
```

### Prediction

To predict sentiment for a text string:

```bash
python main.py predict --text "I love this product!" --model models/sentiment_model.pkl
```

### Running the Web UI

To start the web interface, run:

```bash
uvicorn app:app --reload
```

Then open your browser and navigate to: [http://127.0.0.1:8000](http://127.0.0.1:8000)


## Project Structure

-   `src/`: Source code for data loading, preprocessing, model building, and training.
-   `data/`: Directory for datasets.
-   `models/`: Directory for saved models.
-   `tests/`: Unit tests.
-   `main.py`: CLI entry point.
