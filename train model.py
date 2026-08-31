import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Clean Dataset
df = pd.read_csv("Dataset/clean_dataset.csv")

# Remove missing values
df = df.dropna(subset=["Clean_Review", "Sentiment"])

# Convert review to string
df["Clean_Review"] = df["Clean_Review"].astype(str)

# Features and Target
X = df["Clean_Review"]
y = df["Sentiment"]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model Trained Successfully")

# Prediction
prediction = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy :", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, prediction))

# Save Model
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save Vectorizer
with open("vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

print("\nModel Saved Successfully")
print("Vectorizer Saved Successfully")