# Mini sentiment Analysis code
# a simple NLP sentiment classifier using scikit-learn
# Modelo de clasificacion LogisticRegression

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

# Dataset simple
data = {
    "text": [
        "I love this product",
        "This is terrible",
        "Amazing experience",
        "I hate it",
        "Very good",
        "Worst ever"
    ],
    "label": [1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

print("AI Sentiment Analyzer Ready  (type 'exit' to quit)\n")

# Loop interactivo
while True:
    user_input = input("Enter text: (exit to quit) ")

    if user_input.lower() == "exit":
        print("Bye")
        break

    X_test = vectorizer.transform([user_input])
    pred = model.predict(X_test)[0]

    print("Sentiment:", "Positive" if pred == 1 else "Negative")
