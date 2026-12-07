from reviews import classify

reviews = [
    "The delivery agent behaved rudely with me.",
    "The staff were disrespectful and unprofessional.",
    "Nothing was wrong with my order.",
    "It was okay, neither good nor bad.",
    "Not bad at all, I actually enjoyed it.",
    "I don't hate the food, but it wasn't great.",
    "The food was not cold; it was fresh and hot.",
    "The delivery was not late, it arrived early.",
    "I received the wrong item and the staff refused to help.",
    "The app worked perfectly but the food was overpriced.",
    "The food was delicious, but the packaging was damaged.",
    "I was charged twice for one order.",
    "No complaints, everything was excellent.",
    "The food was average and delivery was normal."
]

predictions = classify(reviews)

for i, (review, prediction) in enumerate(zip(reviews, predictions), 1):
    print(f"\n{i}. {review}")
    print(f"   Theme: {prediction['theme']}")
    print(f"   Sentiment: {prediction['sentiment']}")