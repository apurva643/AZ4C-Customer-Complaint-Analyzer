from reviews import classify

reviews = [
    "Delivery was late and the food was cold.",
    "The food was tasty but the delivery was terrible.",
    "I ordered paneer but received chicken.",
    "The app crashes every time I try to pay.",
    "The delivery person was extremely disrespectful.",
    "Everything was okay, nothing special.",
    "Not bad, actually quite good.",
    "Great, another two hours waiting for my food.",
    "The price was too high for such a small portion.",
    "My order was perfect and arrived on time.",
    "Payment deducted but the order was not placed.",
    "Food was cold, staff were rude, and the app crashed."
]

predictions = classify(reviews)

for review, prediction in zip(reviews, predictions):
    print("\nReview:", review)
    print("Prediction:", prediction)