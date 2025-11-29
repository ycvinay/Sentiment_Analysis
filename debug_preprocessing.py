from src.preprocessing import preprocess_text

text1 = "I love this product!"
text2 = "I did not love this product!"

print(f"Original: {text1}")
print(f"Processed: '{preprocess_text(text1)}'")
print("-" * 20)
print(f"Original: {text2}")
print(f"Processed: '{preprocess_text(text2)}'")
