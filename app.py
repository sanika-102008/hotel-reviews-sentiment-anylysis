from flask import Flask, render_template, request
import pickle
import re
import csv
import os
from datetime import datetime

app = Flask(__name__, static_folder="static")
print("Static Exists:", os.path.exists("static"))
print("Logo Exists:", os.path.exists("static/logo.png"))
print("All Files:", os.listdir())
# ---------------- LOAD MODEL ----------------

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

# ---------------- CLEAN TEXT ----------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z ]', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text.strip()

# ---------------- SAVE REVIEW ----------------

def save_review(name, review, sentiment):

    file_name = "reviews.csv"

    file_exists = os.path.isfile(file_name)

    with open(file_name, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "Name",
                "Review",
                "Sentiment",
                "Date_Time"
            ])

        writer.writerow([
            name,
            review,
            sentiment,
            datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        ])

# ---------------- HOME ----------------

@app.route("/")
def home():

    return render_template("index.html")

# ---------------- PREDICT ----------------

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form["name"]

    review = request.form["review"]

    clean_review = clean_text(review)

    vector = vectorizer.transform([clean_review])

    result = model.predict(vector)[0]

    save_review(name, review, result)

    return render_template(
        "index.html",
        name=name,
        review=review,
        prediction=result
    )
# ---------------- REVIEWS ----------------

@app.route("/reviews")
def reviews():

    data = []

    if os.path.exists("reviews.csv"):

        with open("reviews.csv", "r", encoding="utf-8") as file:

            reader = csv.reader(file)

            next(reader, None)

            data = list(reader)

    return render_template(
        "reviews.html",
        reviews=data
    )

# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():

    total = 0
    positive = 0
    negative = 0
    neutral = 0

    if os.path.exists("reviews.csv"):

        with open("reviews.csv", "r", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                total += 1

                sentiment = row["Sentiment"].strip().lower()

                if sentiment == "positive":
                    positive += 1

                elif sentiment == "negative":
                    negative += 1

                else:
                    neutral += 1

    return render_template(
        "dashboard.html",
        total=total,
        positive=positive,
        negative=negative,
        neutral=neutral
    )

# ---------------- RUN APP ----------------

if __name__ == "__main__":

    app.run(debug=True)