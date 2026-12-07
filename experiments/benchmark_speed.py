
import time
import pandas as pd

from reviews.classifier import classify

df = pd.read_csv("data/reviews.csv")
texts = df["text"].astype(str).tolist()

# Warm up the model first
classify(texts[:10])

start = time.perf_counter()
predictions = classify(texts)
elapsed = time.perf_counter() - start

print("Total reviews:", len(texts))
print("Total prediction time:", round(elapsed, 4), "seconds")
print(
    "Reviews per second:",
    round(len(texts) / elapsed, 2)
)
print(
    "Estimated time per 1,000 reviews:",
    round((elapsed / len(texts)) * 1000, 4),
    "seconds"
)
