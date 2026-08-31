import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("Dataset/TA13.csv")
print(df.head())
print("\nShape:")
print(df.shape)
print("\nColumns:")
print(df.columns)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nData Types:")
print(df.dtypes)
print(df["overall"].value_counts())
print("\nDuplicate Rows:")
print(df.duplicated().sum())
df = df.drop_duplicates()
print("\nMissing Values:")
print(df.isnull().sum())
df = df.dropna()
print(df.shape)

#---rating for result
def sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"
df["Sentiment"] = df["overall"].apply(sentiment)
df["Sentiment"] = df["overall"].apply(sentiment)
print("\nSentiment Count:")
print(df["Sentiment"].value_counts())
print("\nDuplicate Values:")
print(df.duplicated().sum())
df = df.drop_duplicates()
print("\nFinal Shape:")
print(df.shape)
sentiment_count = df["Sentiment"].value_counts()
print(sentiment_count)
#---barchart----
sentiment_count.plot(kind="bar")
plt.title("Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()
#----piechart----
sentiment_count.plot(
    kind="pie",
    autopct="%1.1f%%"
)
plt.title("Sentiment Distribution")
plt.ylabel("")
plt.show()
#---text cleaning-----
import re
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text
df["Clean_Review"] = df["review_text"].apply(clean_text)
import re
def clean_text(text):
    text = str(text).lower()          # lowercase
    text = re.sub(r'[^a-zA-Z ]', '', text)   # remove numbers & symbols
    return text

df["Clean_Review"] = df["review_text"].apply(clean_text)

print(df[["review_text","Clean_Review"]].head())

# ---------------- TF-IDF ----------------

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["Clean_Review"])
y = df["Sentiment"]

print("Feature Matrix Shape :", X.shape)

# ---------------- Train Test Split ----------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data :", X_train.shape)
print("Testing Data :", X_test.shape)

# ---------------- Logistic Regression ----------------

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# ---------------- Prediction ----------------

prediction = model.predict(X_test)

# ---------------- Accuracy ----------------

from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(y_test, prediction))