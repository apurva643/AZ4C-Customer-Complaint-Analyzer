
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from datetime import date, timedelta
from collections import defaultdict
from functools import lru_cache

THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load reviews.csv as a list of dictionaries."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------
# 1. RULE-BASED FALLBACK
# --------------------------------------------------

def _classify_rules(texts: list[str]) -> list[dict]:

    theme_keywords = {
        "late_delivery": [
            "late", "delay", "delayed", "waiting", "waited",
            "didn't arrive", "not arrived", "took too long",
            "hours late", "minutes late"
        ],
        "cold_food": [
            "cold", "ice cold", "ice-cold", "lukewarm",
            "not hot", "went cold", "food was chilly"
        ],
        "wrong_item": [
            "wrong item", "wrong order", "missing item",
            "missing items", "incorrect item", "forgot my",
            "not what i ordered", "different item"
        ],
        "rude_staff": [
            "rude", "shouted", "yelled", "disrespectful",
            "bad attitude", "unhelpful", "impolite",
            "staff was horrible", "driver was rude"
        ],
        "price": [
            "expensive", "overpriced", "too costly",
            "price", "charged extra", "hidden charge",
            "cost too much", "refund", "coupon"
        ],
        "app_issue": [
            "app", "crash", "crashed", "crashing",
            "payment failed", "payment issue", "checkout",
            "login", "logged out", "loading", "glitch",
            "not opening", "coupon failed"
        ],
    }

    negative_words = [
        "bad", "worst", "terrible", "horrible", "awful",
        "disappointed", "disgusting", "cold", "ice cold",
        "late", "rude", "shouted", "yelled", "wrong",
        "missing", "broken", "failed", "crash", "crashed",
        "expensive", "overpriced", "unhappy", "angry",
        "poor", "never again", "waste", "slow",
        "problem", "issue"
    ]

    positive_words = [
        "good", "great", "excellent", "amazing", "love",
        "loved", "delicious", "perfect", "fresh",
        "friendly", "quick", "fast", "wonderful",
        "awesome", "happy", "thank", "best"
    ]

    results = []

    for text in texts:
        review = str(text or "").lower()

        theme_scores = {}

        for theme, keywords in theme_keywords.items():
            matches = [word for word in keywords if word in review]

            if matches:
                theme_scores[theme] = len(matches)

        if theme_scores:
            theme = sorted(
                theme_scores,
                key=lambda item: (-theme_scores[item], item)
            )[0]
        else:
            theme = "other"

        negative_count = sum(
            word in review for word in negative_words
        )

        positive_count = sum(
            word in review for word in positive_words
        )

        sarcasm_phrases = [
            "great, only",
            "well done",
            "just perfect",
            "what a joke",
            "amazing service"
        ]

        if any(phrase in review for phrase in sarcasm_phrases):
            sentiment = "negative"
        elif negative_count > positive_count:
            sentiment = "negative"
        elif positive_count > negative_count:
            sentiment = "positive"
        else:
            sentiment = "neutral"

        results.append({
            "theme": theme,
            "sentiment": sentiment
        })

    return results


# --------------------------------------------------
# 2. MACHINE LEARNING MODELS
# --------------------------------------------------

@lru_cache(maxsize=1)

def _get_models():
    """Train separate theme and sentiment models once."""

    try:
        from sklearn.pipeline import Pipeline, FeatureUnion
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC

        rows = load_reviews()

        labelled = [
            row for row in rows
            if row.get("text", "").strip()
            and row.get("theme") in THEMES
            and row.get("sentiment") in SENTIMENTS
        ]

        if not labelled:
            return None

        texts = [row["text"] for row in labelled]
        themes = [row["theme"] for row in labelled]
        sentiments = [row["sentiment"] for row in labelled]

        def make_features():
            return FeatureUnion([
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

        # SVM for complaint theme
        theme_model = Pipeline([
            ("features", make_features()),
            ("classifier", LinearSVC(
                class_weight="balanced"
            ))
        ])

        # Logistic Regression for sentiment
        sentiment_model = Pipeline([
            ("features", make_features()),
            ("classifier", LogisticRegression(
                max_iter=1500,
                class_weight="balanced"
            ))
        ])

        theme_model.fit(texts, themes)
        sentiment_model.fit(texts, sentiments)

        return theme_model, sentiment_model

    except Exception as error:
        print(
            f"ML model unavailable; using rule-based fallback: {error}"
        )
        return None

# --------------------------------------------------
# 3. CORRECTION FUNCTION
# --------------------------------------------------

def apply_corrections(text, theme, sentiment):

    review = str(text or "").lower()
    if not review.strip():
        return "other", "neutral"

        # Staff-related complaints, accounting for negation
    if re.search(
        r"\b(not|never|wasn't|isn't|weren't|aren't)\s+"
        r"(very\s+)?(rude|disrespectful|unprofessional|impolite)\b",
        review
    ):
                if theme == "rude_staff":
                    theme = "other"

        
    # Staff-related complaints, accounting for negation
    if re.search(
        r"\b(not|never|wasn't|isn't|weren't|aren't)\s+"
        r"(very\s+)?(rude|disrespectful|unprofessional|impolite)\b",
        review
    ):
        if theme == "rude_staff":
            theme = "other"

        # Recover another complaint if one is present
        if re.search(r"\b(late|delayed|delay)\b", review):
            theme = "late_delivery"
        elif re.search(r"\b(cold|lukewarm|not hot)\b", review):
            theme = "cold_food"
        elif re.search(r"\b(app|payment|checkout|crashed)\b", review):
            theme = "app_issue"

        if not re.search(
            r"\b(late|cold|wrong|missing|expensive|overpriced|"
            r"terrible|awful|disgusting|broken|failed)\b",
            review
        ):
            sentiment = "neutral"

    elif re.search(
        r"\b(rude|disrespectful|unprofessional|impolite)\b",
        review
    ):
        theme = "rude_staff"


    # Explicit negation of cold food
    if re.search(
        r"\b(not cold|wasn't cold|was not cold)\b",
        review
    ) and theme == "cold_food":
        theme = "other"

    # Explicit negation of delivery delay
    if re.search(
        r"\b(not late|wasn't late|was not late|not delayed)\b",
        review
    ) and theme == "late_delivery":
        theme = "other"

    # No complaint expressions
    if re.search(
        r"\b(nothing was wrong|nothing wrong|no complaints|"
        r"no issues|no problems)\b",
        review
    ):
        theme = "other"
        sentiment = "neutral"

    # Neutral expressions
    if re.search(
        r"\bneither good nor bad\b|\baverage\b|\bnothing special\b",
        review
    ):
        sentiment = "neutral"

    # A neutral review without a specific complaint belongs to "other".
        if not re.search(
            r"\bcold\b|\blate\b|\bdelayed\b|\bwrong item\b"
            r"|\brude\b|\bdisrespectful\b|\boverpriced\b"
            r"|\bapp\b|\bpayment\b|\bcharged\b",
            review
        ):
            theme = "other"

    # Packaging complaints are not a separate available theme
    if re.search(r"\b(packaging|package)\b", review):
        if not re.search(
            r"\b(cold|late|delayed|wrong item|missing item|"
            r"rude|disrespectful|overpriced|charged twice)\b",
            review
        ):
            theme = "other"

    # Explicit price complaints
    if re.search(
        r"\b(overpriced|charged twice|charged extra|too expensive)\b",
        review
    ):
        theme = "price"

    # Positive expressions
    if re.search(
        r"\b(not bad|actually enjoyed|everything was excellent|"
        r"fresh and hot|arrived early)\b",
        review
    ):
        sentiment = "positive"

    return theme, sentiment


# --------------------------------------------------
# 4. MAIN CLASSIFICATION FUNCTION
# --------------------------------------------------

def classify(texts: list[str]) -> list[dict]:
    """Classify each review by its main theme and sentiment."""

    if not texts:
        return []

    models = _get_models()

    if models is None:
        return _classify_rules(texts)

    theme_model, sentiment_model = models

    clean_texts = [str(text or "") for text in texts]

    predicted_themes = theme_model.predict(clean_texts)
    predicted_sentiments = sentiment_model.predict(clean_texts)

    results = []

    for text, predicted_theme, predicted_sentiment in zip(
        clean_texts,
        predicted_themes,
        predicted_sentiments
    ):

        theme = str(predicted_theme)
        sentiment = str(predicted_sentiment)

        theme, sentiment = apply_corrections(
            text,
            theme,
            sentiment
        )

        results.append({
            "theme": theme,
            "sentiment": sentiment
        })

    return results


# --------------------------------------------------
# 5. WEEKLY REPORT
# --------------------------------------------------

def weekly_report(
    reviews: list[dict],
    week_start: str
) -> list[dict]:
    """Return the top three negative complaint themes in a seven-day period."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    grouped = defaultdict(list)

    texts_to_classify = []
    indexes_to_classify = []

    labels = [None] * len(reviews)

    # Use existing labels wherever available
    for index, review in enumerate(reviews):

        theme = review.get("theme")
        sentiment = review.get("sentiment")

        if theme and sentiment:
            labels[index] = {
                "theme": theme,
                "sentiment": sentiment
            }
        else:
            texts_to_classify.append(review["text"])
            indexes_to_classify.append(index)

    # Classify unlabelled reviews
    predicted = classify(texts_to_classify)

    for index, prediction in zip(
        indexes_to_classify,
        predicted
    ):
        labels[index] = prediction

    # Count negative complaints within the requested week
    for index, review in enumerate(reviews):

        review_date = date.fromisoformat(review["date"])

        if not (start <= review_date <= end):
            continue

        label = labels[index]

        if label["sentiment"] != "negative":
            continue

        if label["theme"] == "other":
            continue

        grouped[label["theme"]].append({
            "date": review_date,
            "index": index,
            "text": review["text"]
        })

    # Sort by count descending, then alphabetically
    sorted_themes = sorted(
        grouped,
        key=lambda theme: (
            -len(grouped[theme]),
            theme
        )
    )

    report = []

    for theme in sorted_themes[:3]:

        earliest_review = min(
            grouped[theme],
            key=lambda item: (
                item["date"],
                item["index"]
            )
        )

        report.append({
            "theme": theme,
            "count": len(grouped[theme]),
            "example": earliest_review["text"]
        })

    return report
