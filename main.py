import argparse
import sys
from src.train import train
from src.predict import predict

def main():
    parser = argparse.ArgumentParser(description="Sentiment Analysis CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the sentiment model")
    train_parser.add_argument("--data", required=True, help="Path to training CSV file")
    train_parser.add_argument("--model", default="models/sentiment_model.pkl", help="Path to save the model")
    train_parser.add_argument("--text_col", default="text", help="Name of the text column in CSV")
    train_parser.add_argument("--label_col", default="label", help="Name of the label column in CSV")
    
    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict sentiment for a text")
    predict_parser.add_argument("--text", required=True, help="Text to analyze")
    predict_parser.add_argument("--model", default="models/sentiment_model.pkl", help="Path to the trained model")
    
    args = parser.parse_args()
    
    if args.command == "train":
        print(f"Starting training with data: {args.data}")
        train(args.data, args.model, args.text_col, args.label_col)
        
    elif args.command == "predict":
        try:
            result = predict(args.text, args.model)
            print("\nPrediction Result:")
            print(f"Text: {result.get('text')}")
            print(f"Sentiment: {result.get('sentiment')}")
            print(f"Confidence: {result.get('confidence', 0):.2f}")
        except Exception as e:
            print(f"Error: {e}")
            
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
