
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/reviews.csv")

# Keep labelled reviews only
labelled = df.dropna(subset=["theme", "sentiment"]).copy()
labelled = labelled[
    (labelled["theme"] != "") &
    (labelled["sentiment"] != "")
]

X = labelled["text"].astype(str)
y_theme = labelled["theme"]
y_sentiment = labelled["sentiment"]

# Use one shared train/test split
X_train, X_test, yt_train, yt_test, ys_train, ys_test = train_test_split(
    X,
    y_theme,
    y_sentiment,
    test_size=0.25,
    random_state=42,
    stratify=y_theme
)

# Theme model
theme_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Sentiment model
sentiment_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train
theme_model.fit(X_train, yt_train)
sentiment_model.fit(X_train, ys_train)

# Predict
theme_predictions = theme_model.predict(X_test)
sentiment_predictions = sentiment_model.predict(X_test)

# Results
print("\n========== MACHINE LEARNING RESULTS ==========")

print(
    "Theme accuracy:",
    round(accuracy_score(yt_test, theme_predictions) * 100, 2),
    "%"
)

print(
    "Sentiment accuracy:",
    round(accuracy_score(ys_test, sentiment_predictions) * 100, 2),
    "%"
)

print("\nTHEME CLASSIFICATION REPORT")
print(classification_report(yt_test, theme_predictions, zero_division=0))

print("\nSENTIMENT CLASSIFICATION REPORT")
print(classification_report(ys_test, sentiment_predictions, zero_division=0))


from sklearn.metrics import confusion_matrix

# Confusion matrices
print("\nTHEME CONFUSION MATRIX")
print("Labels:", theme_model.classes_)
print(confusion_matrix(yt_test, theme_predictions, labels=theme_model.classes_))

print("\nSENTIMENT CONFUSION MATRIX")
print("Labels:", sentiment_model.classes_)
print(confusion_matrix(ys_test, sentiment_predictions, labels=sentiment_model.classes_))

# Inspect incorrect predictions
results = pd.DataFrame({
    "text": X_test.values,
    "actual_theme": yt_test.values,
    "predicted_theme": theme_predictions,
    "actual_sentiment": ys_test.values,
    "predicted_sentiment": sentiment_predictions
})

theme_errors = results[
    results["actual_theme"] != results["predicted_theme"]
]

sentiment_errors = results[
    results["actual_sentiment"] != results["predicted_sentiment"]
]

print("\n========== THEME MISCLASSIFICATIONS ==========")
for _, row in theme_errors.head(15).iterrows():
    print("\nReview:", row["text"])
    print("Actual:", row["actual_theme"])
    print("Predicted:", row["predicted_theme"])

print("\n========== SENTIMENT MISCLASSIFICATIONS ==========")
for _, row in sentiment_errors.head(15).iterrows():
    print("\nReview:", row["text"])
    print("Actual:", row["actual_sentiment"])
    print("Predicted:", row["predicted_sentiment"])


