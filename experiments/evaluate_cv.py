
import re
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

from reviews import load_reviews
from reviews.classifier import apply_corrections


def normalize(text):
    """Normalize text to group identical reviews together."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())



def make_model(model_type):
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True
            )
        )
    ])

    if model_type == "svm":
        classifier = LinearSVC(
            class_weight="balanced"
        )
    else:
        classifier = LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        )

    return Pipeline([
        ("features", features),
        ("classifier", classifier)
    ])



def main():
    reviews = load_reviews()

    # Use only reviews with both labels.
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

    theme_actual = []
    theme_predicted = []
    sentiment_actual = []
    sentiment_predicted = []

    print("5-FOLD STRATIFIED GROUP CROSS-VALIDATION")
    print("=" * 55)
    print(f"Labelled reviews: {len(reviews)}")
    print(f"Unique normalized review groups: {len(set(groups))}")

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(texts, themes, groups),
        start=1
    ):
        X_train = [texts[i] for i in train_idx]
        X_test = [texts[i] for i in test_idx]

        y_theme_train = themes[train_idx]
        y_sentiment_train = sentiments[train_idx]

        y_theme_test = themes[test_idx]
        y_sentiment_test = sentiments[test_idx]

        theme_model = make_model("svm")
        sentiment_model = make_model("logistic")

        theme_model.fit(X_train, y_theme_train)
        sentiment_model.fit(X_train, y_sentiment_train)

        predicted_themes = theme_model.predict(X_test)
        predicted_sentiments = sentiment_model.predict(X_test)

        # Apply the same correction layer as the production classifier.
        corrected = [
            apply_corrections(text, theme, sentiment)
            for text, theme, sentiment in zip(
                X_test,
                predicted_themes,
                predicted_sentiments
            )
        ]

        predicted_themes = [item[0] for item in corrected]
        predicted_sentiments = [item[1] for item in corrected]

        theme_actual.extend(y_theme_test)
        theme_predicted.extend(predicted_themes)

        sentiment_actual.extend(y_sentiment_test)
        sentiment_predicted.extend(predicted_sentiments)

        print(f"\nFold {fold}")
        print(f"Training reviews: {len(train_idx)}")
        print(f"Testing reviews: {len(test_idx)}")
        print(
            "Theme accuracy:",
            f"{accuracy_score(y_theme_test, predicted_themes) * 100:.2f}%"
        )
        print(
            "Sentiment accuracy:",
            f"{accuracy_score(y_sentiment_test, predicted_sentiments) * 100:.2f}%"
        )

    print("\n" + "=" * 55)
    print("OVERALL CROSS-VALIDATION RESULTS")
    print("=" * 55)

    print(
        "Theme accuracy:",
        f"{accuracy_score(theme_actual, theme_predicted) * 100:.2f}%"
    )
    print(
        "Sentiment accuracy:",
        f"{accuracy_score(sentiment_actual, sentiment_predicted) * 100:.2f}%"
    )

    print(
        "Theme macro F1:",
        f"{f1_score(theme_actual, theme_predicted, average='macro'):.3f}"
    )
    print(
        "Sentiment macro F1:",
        f"{f1_score(sentiment_actual, sentiment_predicted, average='macro'):.3f}"
    )


if __name__ == "__main__":
    main()
