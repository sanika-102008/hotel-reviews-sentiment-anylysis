import pickle
import re

# Load Model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Load Vectorizer
with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# User Input
name = input("Enter Your Name: ")
review = input("Enter Your Review: ")

# Clean Review
review = clean_text(review)

# Convert into Vector
review_vector = vectorizer.transform([review])

# Prediction
result = model.predict(review_vector)

# Output
print("\n==============================")
print("Hello,", name)
print("Review Sentiment:", result[0])
print("==============================")