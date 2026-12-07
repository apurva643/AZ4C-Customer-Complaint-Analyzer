# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your Notes

### Project Overview

This project classifies TiffinRocket customer reviews by their main complaint theme and sentiment. It also generates weekly reports showing the three most frequent negative complaint themes, along with an example review for each.

The classifier uses a combination of machine learning and a small rule-based correction layer.

### ServeInsight Dashboard

ServeInsight is an interactive customer feedback analytics dashboard built using Streamlit and Plotly.

It allows users to:

- View overall review and sentiment statistics.
- Analyse complaint themes and sentiment distributions.
- Filter reviews by sentiment, category and date.
- Classify individual customer reviews.
- Upload CSV files for batch classification.
- Explore customer feedback through interactive visualisations.

The dashboard provides an accessible way to explore the classifier's results and understand recurring customer complaints.

### How to Run

**1. Install the dependencies**

```bash
pip install -r requirements.txt
```

**2. Generate your dataset**

Use the email address associated with your AZ4C invitation:

```bash
python data/generate.py --me your.email@example.com
```

**3. Run the tests**

```bash
python -m pytest -v
```

**4. Generate the weekly reports**

```bash
python run_weekly_report.py
```

**5. Use the classifier in Python**

```python
from reviews import classify, weekly_report

reviews = [
    "My food arrived cold and the delivery was late.",
    "The staff was very polite."
]

print(classify(reviews))
```

### Project Structure

```text
AZ4C-Customer-Complaint-Analyzer/
│
├── reviews/
│   ├── __init__.py
│   ├── classifier.py
│   └── llm.py
│
├── data/
│   └── generate.py
│
├── tests/
│   ├── test_sample.py
│   └── test_custom.py
│
├── experiments/
│   ├── evaluate_rules.py
│   ├── evaluate_ml.py
│   ├── evaluate_ml_v2.py
│   ├── evaluate_grouped.py
│   ├── evaluate_cv.py
│   ├── error_analysis.py
│   ├── compare_svm.py
│   ├── benchmark_speed.py
│   ├── save_predictions.py
│   └── inspect_unlabelled.py
│
├── run_weekly_report.py
├── requirements.txt
├── README.md
└── RESEARCH.md
```

The review dataset and generated prediction file are created locally and are not included in the repository.

### Approach

I started with a keyword-based classifier and then experimented with TF-IDF and different machine-learning algorithms.

The final classifier uses:

- Word-level TF-IDF features to capture words and phrases.
- Character-level TF-IDF features to help with spelling variations and informal text.
- Linear SVM for complaint theme classification.
- Logistic Regression for sentiment classification.
- A rule-based correction layer for selected expressions, including negation and neutral wording.

I chose a hybrid approach because Linear SVM performed better for theme classification, while Logistic Regression maintained good sentiment results.

The `classify()` function returns one theme and one sentiment for each review. The `weekly_report()` function counts negative complaints, excludes the `other` category, and returns the three most frequent themes with example reviews.

### Testing and Evaluation

I evaluated the classifier using grouped validation methods to reduce the risk of duplicate reviews appearing in both training and testing data.

The final model was evaluated using five-fold Stratified Group Cross-Validation on the 600 labelled reviews.

**Final results (5-fold Stratified Group Cross-Validation):**

- Theme accuracy: 89.33%
- Sentiment accuracy: 85.67%
- Theme macro F1-score: 0.878
- Sentiment macro F1-score: 0.809

The evaluation used 600 labelled reviews grouped by normalized review text to reduce duplicate leakage between training and testing folds. The fixed rule-based correction layer used by the production classifier was also applied to held-out predictions.

All 11 local tests passed.

These results are based on grouped cross-validation on the supplied labelled dataset. Performance on hidden evaluation data may differ.

### Working with Unlabelled Reviews

The dataset included 908 reviews without existing theme and sentiment labels. I used the final classifier to generate predictions for these reviews and saved the results separately in `data/unlabelled_predictions.csv`.

Among these model-generated predictions, negative sentiment was the most frequent, with 540 reviews. The most common predicted theme was `other` with 322 reviews.

These predictions have not been manually verified. Therefore, they are treated as exploratory results and not as confirmed customer feedback statistics.

### Challenges and Improvements

Some of the difficult parts of this project were handling reviews with multiple complaints, informal language, Hinglish, spelling mistakes, sarcasm, and neutral feedback.

The model can sometimes identify a complaint correctly but assign a different primary theme from the supplied label, especially when a review mentions multiple issues.

With more time, I would focus on improving the handling of mixed complaints and multilingual expressions, reviewing ambiguous training labels, and testing the classifier on a larger independently labelled dataset.

### AI Assistance Disclosure

AI assistance was used during development to understand the assignment, explore classification approaches, debug code, develop test cases, analyse errors, and improve documentation.

I reviewed the suggested changes and ran the implementation and tests locally. The classifier uses locally trained scikit-learn models. I did not use an external AI classification API.

The reported evaluation results come from my local experiments. No hidden evaluation results are claimed.
