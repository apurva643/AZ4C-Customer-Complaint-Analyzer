
import re
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from reviews.classifier import _classify_rules


# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

df = pd.read_csv("data/reviews.csv")

labelled = df.dropna(subset=["theme", "sentiment"]).copy()
labelled = labelled[
    (labelled["theme"] != "") &
    (labelled["sentiment"] != "")
].reset_index(drop=True)

X = labelled["text"].astype(str)
y_theme = labelled["theme"]
y_sentiment = labelled["sentiment"]

# Group normalized duplicates together.
groups = (
    X.str.lower()
     .str.replace(r"[^a-z0-9]+", " ", regex=True)
     .str.strip()
)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y_theme, groups=groups)
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
yt_train, yt_test = y_theme.iloc[train_idx], y_theme.iloc[test_idx]
ys_train, ys_test = y_sentiment.iloc[train_idx], y_sentiment.iloc[test_idx]

print("Training reviews:", len(train_idx))
print("Testing reviews:", len(test_idx))

print("\nTest sentiment distribution:")
print(ys_test.value_counts())

print("\nTest theme distribution:")
print(yt_test.value_counts())

sentiment_baseline = (
    ys_test.value_counts(normalize=True).max() * 100
)

theme_baseline = (
    yt_test.value_counts(normalize=True).max() * 100
)

print("\nMajority-class baselines:")
print(f"Sentiment baseline: {sentiment_baseline:.2f}%")
print(f"Theme baseline: {theme_baseline:.2f}%")
print(
    "Duplicate groups shared across splits:",
    len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]))
)


# --------------------------------------------------
# 2. MODEL DEFINITIONS
# --------------------------------------------------

def make_word_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1500,
            class_weight="balanced"
        ))
    ])


def make_word_char_model():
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


# --------------------------------------------------
# 3. CORRECTION LAYER
# --------------------------------------------------

def apply_corrections(text, theme, sentiment):
    review = str(text).lower()

    theme = str(theme)
    sentiment = str(sentiment)

    negated_cold = bool(re.search(
        r"\bnot cold\b|\bwasn't cold\b|\bwas not cold\b",
        review
    ))

    negated_late = bool(re.search(
        r"\bnot late\b|\bwasn't late\b|\bwas not late\b"
        r"|\bnot delayed\b",
        review
    ))

    if negated_cold and theme == "cold_food":
        theme = "other"

    if negated_late and theme == "late_delivery":
        theme = "other"

    if re.search(
        r"\bnothing was wrong\b|\bno complaints\b"
        r"|\bno issues\b|\bno problems\b",
        review
    ):
        theme = "other"

    if re.search(
        r"\boverpriced\b|\bcharged twice\b"
        r"|\bcharged extra\b|\btoo expensive\b",
        review
    ):
        theme = "price"

    if re.search(
        r"\bneither good nor bad\b|\baverage\b"
        r"|\bnothing special\b",
        review
    ):
        sentiment = "neutral"

    elif re.search(
        r"\bnot bad\b|\bno complaints\b"
        r"|\bactually enjoyed\b|\beverything was excellent\b"
        r"|\bfresh and hot\b|\barrived early\b",
        review
    ):
        sentiment = "positive"

    return theme, sentiment


# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate(name, theme_model, sentiment_model, use_corrections=False):

    theme_predictions = theme_model.predict(X_test)
    sentiment_predictions = sentiment_model.predict(X_test)

    if use_corrections:
        corrected = [
            apply_corrections(text, theme, sentiment)
            for text, theme, sentiment in zip(
                X_test,
                theme_predictions,
                sentiment_predictions
            )
        ]

        theme_predictions = [item[0] for item in corrected]
        sentiment_predictions = [item[1] for item in corrected]

    theme_accuracy = accuracy_score(
        yt_test, theme_predictions
    ) * 100

    sentiment_accuracy = accuracy_score(
        ys_test, sentiment_predictions
    ) * 100

    theme_macro = f1_score(
        yt_test, theme_predictions, average="macro"
    )

    sentiment_macro = f1_score(
        ys_test, sentiment_predictions, average="macro"
    )

    return {
        "Model": name,
        "Theme accuracy": round(theme_accuracy, 2),
        "Sentiment accuracy": round(sentiment_accuracy, 2),
        "Theme macro F1": round(theme_macro, 3),
        "Sentiment macro F1": round(sentiment_macro, 3)
    }


# --------------------------------------------------
# 5. TRAIN AND COMPARE MODELS
# --------------------------------------------------

results = []
# Evaluate rule-based classifier on the same grouped test set
print("\nEvaluating rule-based baseline...")

rule_predictions = _classify_rules(X_test.tolist())

rule_themes = [item["theme"] for item in rule_predictions]
rule_sentiments = [item["sentiment"] for item in rule_predictions]

results.append({
    "Model": "Keyword and rules",
    "Theme accuracy": round(
        accuracy_score(yt_test, rule_themes) * 100, 2
    ),
    "Sentiment accuracy": round(
        accuracy_score(ys_test, rule_sentiments) * 100, 2
    ),
    "Theme macro F1": round(
        f1_score(yt_test, rule_themes, average="macro"), 3
    ),
    "Sentiment macro F1": round(
        f1_score(ys_test, rule_sentiments, average="macro"), 3
    )
})

print("\nTraining word-only models...")

word_theme = make_word_model()
word_sentiment = make_word_model()

word_theme.fit(X_train, yt_train)
word_sentiment.fit(X_train, ys_train)

results.append(
    evaluate("Word TF-IDF", word_theme, word_sentiment)
)


print("\nTraining word + character models...")

combined_theme = make_word_char_model()
combined_sentiment = make_word_char_model()

combined_theme.fit(X_train, yt_train)
combined_sentiment.fit(X_train, ys_train)

results.append(
    evaluate(
        "Word + character TF-IDF",
        combined_theme,
        combined_sentiment
    )
)

print("\nEvaluating hybrid correction layer...")

# Detailed per-class evaluation of the hybrid model
raw_themes = combined_theme.predict(X_test)
raw_sentiments = combined_sentiment.predict(X_test)

corrected = [
    apply_corrections(text, theme, sentiment)
    for text, theme, sentiment in zip(
        X_test, raw_themes, raw_sentiments
    )
]



# Show actual classification mistakes
corrected_themes = [item[0] for item in corrected]
corrected_sentiments = [item[1] for item in corrected]

print("\n========== THEME MISCLASSIFICATIONS ==========")

for text, actual, predicted in zip(
    X_test, yt_test, corrected_themes
):
    if actual != predicted:
        print(f"\nReview: {text}")
        print(f"Actual: {actual} | Predicted: {predicted}")

print("\n========== SENTIMENT MISCLASSIFICATIONS ==========")

for text, actual, predicted in zip(
    X_test, ys_test, corrected_sentiments
):
    if actual != predicted:
        print(f"\nReview: {text}")
        print(f"Actual: {actual} | Predicted: {predicted}")


# --------------------------------------------------
# 6. DISPLAY RESULTS
# --------------------------------------------------
results.append(
    evaluate(
        "Word + character + corrections",
        combined_theme,
        combined_sentiment,
        use_corrections=True
    )
)
results_df = pd.DataFrame(results)

print("\n========== GROUPED MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nEvaluation completed.")
