
import pandas as pd
from reviews.classifier import classify

# Load original dataset
df = pd.read_csv("data/reviews.csv")

# Select reviews without complete labels
mask = (
    df["theme"].isna()
    | (df["theme"].astype(str).str.strip() == "")
    | df["sentiment"].isna()
    | (df["sentiment"].astype(str).str.strip() == "")
)

unlabelled = df.loc[mask].copy()

# Generate predictions
predictions = classify(unlabelled["text"].astype(str).tolist())

unlabelled["predicted_theme"] = [p["theme"] for p in predictions]
unlabelled["predicted_sentiment"] = [p["sentiment"] for p in predictions]

# Save separately. Do not modify the original dataset.
output_path = "data/unlabelled_predictions.csv"
unlabelled.to_csv(output_path, index=False)

print("Predictions saved successfully!")
print("Rows saved:", len(unlabelled))
print("File:", output_path)
