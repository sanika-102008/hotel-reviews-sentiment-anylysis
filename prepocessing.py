import pandas as pd
import re

# Load Dataset
df = pd.read_csv("Dataset/TA13.csv")

# Remove Missing Values
df = df.dropna()

# Remove Duplicate Values
df = df.drop_duplicates()

# Create Sentiment Column
def sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df["Sentiment"] = df["overall"].apply(sentiment)

# Text Cleaning Function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Apply Cleaning
df["Clean_Review"] = df["review_text"].apply(clean_text)

print(df[["review_text", "Clean_Review", "Sentiment"]].head())

# Save Clean Dataset
df.to_csv("Dataset/clean_dataset.csv", index=False)

print("\nClean Dataset Saved Successfully")