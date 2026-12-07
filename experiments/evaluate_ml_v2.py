
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("data/reviews.csv")

labelled = df.dropna(subset=["theme", "sentiment"]).copy()
labelled = labelled[
    (labelled["theme"] != "") &
    (labelled["sentiment"] != "")
]

X = labelled["text"].astype(str)
y_theme = labelled["theme"]
y_sentiment = labelled["sentiment"]

X_train, X_test, yt_train, yt_test, ys_train, ys_test = train_test_split(
    X,
    y_theme,
    y_sentiment,
    test_size=0.25,
    random_state=42,
    stratify=y_theme
)

def make_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True
        ))
    ])

    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        ))
    ])

theme_model = make_model()
sentiment_model = make_model()

theme_model.fit(X_train, yt_train)
sentiment_model.fit(X_train, ys_train)

theme_predictions = theme_model.predict(X_test)
sentiment_predictions = sentiment_model.predict(X_test)

print("\n========== WORD + CHARACTER MODEL ==========")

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

print("\nTHEME REPORT")
print(classification_report(yt_test, theme_predictions, zero_division=0))

print("\nSENTIMENT REPORT")
print(classification_report(ys_test, sentiment_predictions, zero_division=0))
