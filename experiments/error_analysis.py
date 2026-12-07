
import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_cv import make_model
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reviews import load_reviews
from reviews.classifier import apply_corrections

from evaluate_cv import make_model


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def analyse_predictions(actual, predicted, labels, title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print("\nAccuracy:", f"{accuracy_score(actual, predicted) * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        actual,
        predicted,
        labels=labels,
        zero_division=0
    ))

    matrix = confusion_matrix(actual, predicted, labels=labels)

    print("\nConfusion Matrix")
    print("Rows = Actual | Columns = Predicted")
    print(pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    ).to_string())


def main():
    reviews = load_reviews()

    reviews = [
        r for r in reviews
        if r.get("theme") and r.get("sentiment")
    ]

    texts = [str(r["text"]) for r in reviews]
    themes = np.array([r["theme"] for r in reviews])
    sentiments = np.array([r["sentiment"] for r in reviews])
    groups = np.array([normalize(t) for t in texts])

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    actual_themes = []
    predicted_themes = []
    actual_sentiments = []
    predicted_sentiments = []
    errors = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(texts, themes, groups),
        start=1
    ):
        X_train = [texts[i] for i in train_idx]
        X_test = [texts[i] for i in test_idx]

        theme_model = make_model("svm")
        sentiment_model = make_model("logistic")

        theme_model.fit(X_train, themes[train_idx])
        sentiment_model.fit(X_train, sentiments[train_idx])

        raw_themes = theme_model.predict(X_test)
        raw_sentiments = sentiment_model.predict(X_test)

        for i, text, raw_theme, raw_sentiment in zip(
            test_idx, X_test, raw_themes, raw_sentiments
        ):
            theme, sentiment = apply_corrections(
                text, raw_theme, raw_sentiment
            )

            actual_theme = themes[i]
            actual_sentiment = sentiments[i]

            actual_themes.append(actual_theme)
            predicted_themes.append(theme)

            actual_sentiments.append(actual_sentiment)
            predicted_sentiments.append(sentiment)

            if theme != actual_theme or sentiment != actual_sentiment:
                errors.append({
                    "fold": fold,
                    "text": text,
                    "actual_theme": actual_theme,
                    "predicted_theme": theme,
                    "actual_sentiment": actual_sentiment,
                    "predicted_sentiment": sentiment
                })

    theme_labels = [
        "late_delivery", "cold_food", "wrong_item",
        "rude_staff", "price", "app_issue", "other"
    ]

    sentiment_labels = ["positive", "negative", "neutral"]

    analyse_predictions(
        actual_themes,
        predicted_themes,
        theme_labels,
        "THEME CLASSIFICATION"
    )

    analyse_predictions(
        actual_sentiments,
        predicted_sentiments,
        sentiment_labels,
        "SENTIMENT CLASSIFICATION"
    )

    print("\n" + "=" * 65)
    print("MISCLASSIFIED REVIEW EXAMPLES")
    print("=" * 65)

    for error in errors[:30]:
        print(f"\nFold: {error['fold']}")
        print("Review:", error["text"])
        print(
            "Theme:",
            error["actual_theme"],
            "->",
            error["predicted_theme"]
        )
        print(
            "Sentiment:",
            error["actual_sentiment"],
            "->",
            error["predicted_sentiment"]
        )

    print(f"\nTotal reviews with at least one error: {len(errors)}")
    print(f"Total labelled reviews evaluated: {len(reviews)}")


if __name__ == "__main__":
    main()
