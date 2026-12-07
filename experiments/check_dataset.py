
import pandas as pd

df = pd.read_csv("data/reviews.csv")

labelled = df.dropna(subset=["theme", "sentiment"]).copy()
labelled = labelled[
    (labelled["theme"] != "") &
    (labelled["sentiment"] != "")
]

# Normalize text for duplicate checking
labelled["normalized"] = (
    labelled["text"]
    .astype(str)
    .str.lower()
    .str.replace(r"[^a-z0-9]+", " ", regex=True)
    .str.strip()
)

duplicates = labelled[
    labelled.duplicated("normalized", keep=False)
].sort_values("normalized")

print("Total labelled reviews:", len(labelled))
print("Exact normalized duplicate rows:", len(duplicates))

if len(duplicates):
    print("\nDuplicate review examples:")
    print(
        duplicates[
            ["text", "theme", "sentiment"]
        ].head(20).to_string(index=False)
    )

    conflicts = duplicates.groupby("normalized").agg(
        theme_count=("theme", "nunique"),
        sentiment_count=("sentiment", "nunique")
    )

    print(
        "\nDuplicate groups with conflicting labels:",
        len(conflicts[
            (conflicts["theme_count"] > 1) |
            (conflicts["sentiment_count"] > 1)
        ])
    )
else:
    print("No exact normalized duplicates found.")
