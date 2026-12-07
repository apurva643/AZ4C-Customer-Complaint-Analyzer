
import pandas as pd
from reviews.classifier import classify

df = pd.read_csv("data/reviews.csv")

unlabelled = df[
    df["theme"].isna() | (df["theme"].astype(str).str.strip() == "") |
    df["sentiment"].isna() | (df["sentiment"].astype(str).str.strip() == "")
].copy()

print("Unlabelled reviews:", len(unlabelled))

predictions = classify(unlabelled["text"].astype(str).tolist())

unlabelled["predicted_theme"] = [p["theme"] for p in predictions]
unlabelled["predicted_sentiment"] = [p["sentiment"] for p in predictions]

print("\nPredicted theme distribution:")
print(unlabelled["predicted_theme"].value_counts())

print("\nPredicted sentiment distribution:")
print(unlabelled["predicted_sentiment"].value_counts())

print("\nSample predictions:")
print(unlabelled[["text", "predicted_theme", "predicted_sentiment"]].head(15).to_string(index=False))
