
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from reviews import classify

# Load the generated dataset
df = pd.read_csv("data/reviews.csv")

# Keep only reviews that have both labels
labelled = df.dropna(subset=["theme", "sentiment"]).copy()
labelled = labelled[
    (labelled["theme"] != "") &
    (labelled["sentiment"] != "")
]

print("Total reviews:", len(df))
print("Labelled reviews:", len(labelled))
print("Unlabelled reviews:", len(df) - len(labelled))

# Keep the same test split for future model comparisons
train_data, test_data = train_test_split(
    labelled,
    test_size=0.25,
    random_state=42,
    stratify=labelled["theme"]
)

# Run the keyword-based classifier on unseen reviews
predictions = classify(test_data["text"].tolist())

predicted_themes = [item["theme"] for item in predictions]
predicted_sentiments = [item["sentiment"] for item in predictions]

# Calculate accuracy
theme_accuracy = accuracy_score(
    test_data["theme"],
    predicted_themes
)

sentiment_accuracy = accuracy_score(
    test_data["sentiment"],
    predicted_sentiments
)

print("\n========== RULE-BASED MODEL RESULTS ==========")
print(f"Theme accuracy: {theme_accuracy:.2%}")
print(f"Sentiment accuracy: {sentiment_accuracy:.2%}")

print("\nTheme classification report:")
print(classification_report(
    test_data["theme"],
    predicted_themes,
    zero_division=0
))

print("\nSentiment classification report:")
print(classification_report(
    test_data["sentiment"],
    predicted_sentiments,
    zero_division=0
))
