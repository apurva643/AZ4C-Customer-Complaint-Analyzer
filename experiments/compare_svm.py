
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import re
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

from reviews import load_reviews
from reviews.classifier import apply_corrections


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def make_model(model_type):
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

    if model_type == "logistic":
        classifier = LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        )
    else:
        classifier = LinearSVC(
            class_weight="balanced"
        )

    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("features", features),
        ("classifier", classifier)
    ])


def evaluate_model(reviews, folds, model_type):
    texts = [str(r["text"]) for r in reviews]
    themes = [r["theme"] for r in reviews]
    sentiments = [r["sentiment"] for r in reviews]

    theme_predictions = [None] * len(reviews)
    sentiment_predictions = [None] * len(reviews)

    for train_idx, test_idx in folds:
        for target, predictions in [
            ("theme", theme_predictions),
            ("sentiment", sentiment_predictions)
        ]:
            model = make_model(model_type)

            y_train = [reviews[i][target] for i in train_idx]
            model.fit(
                [texts[i] for i in train_idx],
                y_train
            )

            raw_predictions = model.predict(
                [texts[i] for i in test_idx]
            )

            for index, prediction in zip(test_idx, raw_predictions):
                predictions[index] = prediction

    corrected_themes = []
    corrected_sentiments = []

    for text, theme, sentiment in zip(
        texts, theme_predictions, sentiment_predictions
    ):
        corrected_theme, corrected_sentiment = apply_corrections(
            text, theme, sentiment
        )
        corrected_themes.append(corrected_theme)
        corrected_sentiments.append(corrected_sentiment)
    return {
        "theme_accuracy": accuracy_score(themes, corrected_themes),
        "sentiment_accuracy": accuracy_score(
            sentiments, corrected_sentiments
        ),
        "theme_f1": f1_score(
            themes, corrected_themes, average="macro"
        ),
        "sentiment_f1": f1_score(
            sentiments, corrected_sentiments, average="macro"
        )
    }


def main():
    reviews = load_reviews()
    reviews = [
        r for r in reviews
        if r.get("theme") and r.get("sentiment")
    ]

    groups = [normalize(r["text"]) for r in reviews]
    y = [r["theme"] for r in reviews]

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    folds = list(splitter.split(
        [r["text"] for r in reviews],
        y,
        groups
    ))

    print("FIVE-FOLD GROUPED MODEL COMPARISON")
    print("Labelled reviews:", len(reviews))

    for model_type in ["logistic", "svm"]:
        result = evaluate_model(reviews, folds, model_type)

        print(f"\n{model_type.upper()}")
        print(f"Theme accuracy:     {result['theme_accuracy']:.2%}")
        print(f"Sentiment accuracy: {result['sentiment_accuracy']:.2%}")
        print(f"Theme macro F1:     {result['theme_f1']:.3f}")
        print(f"Sentiment macro F1: {result['sentiment_f1']:.3f}")


if __name__ == "__main__":
    main()
