# Research Note: Customer Complaint Classification and ServeInsight

## 1. Introduction

The aim of this project was to classify customer reviews into one of seven complaint themes and three sentiment categories.

After experimenting with rule-based and machine-learning approaches, I selected a hybrid model:

- **Linear SVM** for complaint theme classification.
- **Logistic Regression** for sentiment classification.
- A rule-based correction layer for selected expressions and edge cases.

The models use word-level and character-level TF-IDF features to recognise words, phrases and spelling variations.

## 2. Experiments and Model Comparison

I initially compared rule-based classification with different machine-learning approaches using 451 training reviews and 149 testing reviews.

I used `GroupShuffleSplit` and grouped normalized duplicate reviews to reduce data leakage.

| Approach | Theme accuracy | Sentiment accuracy |
|---|---:|---:|
| Keyword and rules | 62.42% | 55.70% |
| Word TF-IDF + Logistic Regression | 80.54% | 84.56% |
| Word + character TF-IDF + Logistic Regression | 83.22% | 85.23% |
| Earlier Logistic Regression hybrid | 83.89% | 85.23% |

I later compared Logistic Regression and Linear SVM using five-fold stratified grouped cross-validation.

| Model | Theme accuracy | Sentiment accuracy |
|---|---:|---:|
| Logistic Regression for both tasks | 87.33% | 85.50% |
| Linear SVM + Logistic Regression | **89.33%** | **85.50%** |

I selected Linear SVM for themes because it improved theme accuracy while maintaining sentiment performance.

The optional external AI classification model was not used. The classifier runs locally using Python and scikit-learn.

*Note: The initial grouped train-test results and later cross-validation results are separate experiments.*

## 3. Five-Fold Stratified Group Cross-Validation

I evaluated the final classifier on all 600 labelled reviews using five-fold Stratified Group Cross-Validation.

Reviews were grouped by normalized text to prevent identical reviews from appearing in both training and validation portions of a fold.

### Fold-wise results

| Fold | Training | Testing | Theme accuracy | Sentiment accuracy |
|---|---:|---:|---:|---:|
| 1 | 479 | 121 | 84.30% | 81.82% |
| 2 | 479 | 121 | 91.74% | 90.91% |
| 3 | 484 | 116 | 87.07% | 87.93% |
| 4 | 480 | 120 | 90.00% | 85.00% |
| 5 | 478 | 122 | 93.44% | 82.79% |

### Overall results

- **Theme accuracy:** 89.33%
- **Sentiment accuracy:** 85.67%
- **Theme macro F1-score:** 0.878
- **Sentiment macro F1-score:** 0.809

Theme classification was relatively consistent across folds, while sentiment performance showed more variation.

The correction layer was included in this production-aligned evaluation. Since the rules were developed iteratively using the supplied dataset, the results should not be considered a completely untouched independent test.

## 4. Error Analysis

Some reviews were more difficult to classify because of:

- Multiple complaints in one review.
- Hinglish and spelling variations.
- Sarcasm and informal expressions.
- Mixed positive and negative feedback.
- Neutral reviews containing mild criticism.

Neutral sentiment was particularly challenging because some reviews did not express a clearly positive or negative opinion.

The dataset documentation also mentioned that approximately 3% of the supplied labels might be incorrect. I did not independently verify all these labels, which may have affected the evaluation.

## 5. Duplicate Review Analysis

I checked for repeated reviews by converting text to lowercase and removing non-alphanumeric characters.

This helped identify reviews that were essentially identical despite differences in punctuation or capitalization.

The grouped evaluation used normalized review text to prevent duplicate groups from appearing across training and testing data. No duplicate groups with conflicting theme or sentiment labels were found.

## 6. Analysis of Unlabelled Reviews

The dataset contained 908 reviews without existing theme and sentiment labels. I used the final classifier to generate predictions for these reviews.

### Predicted themes

| Theme | Reviews |
|---|---:|
| Other | 322 |
| Rude staff | 151 |
| Price | 121 |
| Late delivery | 94 |
| Wrong item | 76 |
| Cold food | 72 |
| App issue | 72 |

### Predicted sentiment

| Sentiment | Reviews |
|---|---:|
| Negative | 540 |
| Neutral | 195 |
| Positive | 173 |

Approximately 59.5% of the unlabelled reviews were predicted as negative.

These are model-generated predictions, not verified labels. Their actual accuracy cannot be determined without manually labelled data.

## 7. Runtime and Cost

I benchmarked the final classifier on 1,508 reviews.

- Total prediction time: 0.2955 seconds.
- Processing speed: approximately 5,103.98 reviews per second.
- Estimated time per 1,000 reviews: 0.1959 seconds.
- External AI API cost: $0.

The benchmark measures warm inference time and excludes model training. Actual performance may vary depending on hardware.

## 8. ServeInsight Dashboard

I developed **ServeInsight**, an interactive customer feedback analytics dashboard using Streamlit and Plotly.

Its main features include:

- Review and sentiment statistics.
- Complaint theme distribution.
- Sentiment visualisations.
- Filters for complaint category, sentiment and date.
- Individual review classification.
- CSV upload for batch classification.
- Complaint analytics and model information.

The dashboard provides an accessible way to explore customer feedback without directly running Python scripts.

## 9. Limitations and Possible Improvements

The main limitations include difficulty handling multiple complaints, Hinglish, spelling variations, sarcasm and ambiguous sentiment.

Possible improvements include:

- Adding more representative training examples.
- Improving multilingual and informal text handling.
- Reviewing ambiguous or potentially incorrect labels.
- Testing on a larger independently labelled dataset.

I also avoided adding excessive correction rules because too many special cases could cause overfitting.

## 10. AI Use and Research Transparency

The optional external AI classification model was not used.

AI assistance was used during development for understanding requirements, exploring approaches, debugging, developing test ideas and improving documentation. I reviewed and tested the implementation locally.

The final classifier uses locally trained scikit-learn models and does not depend on external AI classification APIs.

All reported evaluation metrics come from local experiments. Predictions on unlabelled reviews are clearly identified as unverified model predictions.