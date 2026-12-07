# Research Note: TiffinRocket Customer Complaint Classification

## 1. Introduction

The aim of this project was to build a classifier that can identify the main complaint theme and sentiment expressed in customer reviews.

The dataset contains seven complaint themes and three sentiment categories. I experimented with rule-based classification and machine-learning models to find an approach that performed well on the labelled reviews.

After comparing the results, I selected a hybrid model:

- **Linear SVM** for classifying complaint themes.
- **Logistic Regression** for classifying sentiment.
- A small rule-based correction layer for selected expressions and edge cases.

The models use both word-level and character-level TF-IDF features. This helps the classifier consider not only the words used in a review but also some spelling variations and character patterns.

## 2. Experiments and Model Comparison

I started with a rule-based classifier and then tested different TF-IDF and machine-learning combinations.

### Initial grouped train-test evaluation

For the first experiment, I used 451 labelled reviews for training and 149 for testing. I used `GroupShuffleSplit` with a 25% test size and `random_state=42`.

Reviews with identical normalized text were kept in the same group to reduce the risk of data leakage. No duplicate groups were shared between the training and testing sets.

The results were:

- **Keyword and rule-based classifier:** 62.42% theme accuracy and 55.70% sentiment accuracy.
- **Word TF-IDF with Logistic Regression:** 80.54% theme accuracy and 84.56% sentiment accuracy.
- **Word and character TF-IDF with Logistic Regression:** 83.22% theme accuracy and 85.23% sentiment accuracy.
- **Earlier Logistic Regression hybrid with corrections:** 83.89% theme accuracy and 85.23% sentiment accuracy.

The earlier Logistic Regression hybrid also achieved a theme macro F1-score of 0.808 and a sentiment macro F1-score of 0.819.

The machine-learning approaches performed considerably better than the initial rule-based classifier. Adding character-level features also improved the results.

These figures are from the initial grouped train-test experiment. They are separate from the five-fold cross-validation results discussed below.

### Comparing Logistic Regression and Linear SVM

I then compared Logistic Regression and Linear SVM using five-fold stratified grouped cross-validation.

The results showed:

**Logistic Regression for both tasks**
- Theme accuracy: 87.33%
- Sentiment accuracy: 85.50%
- Theme macro F1: 0.855
- Sentiment macro F1: 0.805

**Linear SVM for themes and Logistic Regression for sentiment**
- Theme accuracy: 89.33%
- Sentiment accuracy: 85.50%
- Theme macro F1: 0.878
- Sentiment macro F1: 0.805

I chose the second combination because it improved theme classification while maintaining the same sentiment accuracy.

The optional external AI classification model was not used. The final classifier runs locally using Python and scikit-learn.

## 3. Five-Fold Stratified Group Cross-Validation

To evaluate the final model more thoroughly, I used five-fold Stratified Group Cross-Validation on the 600 labelled reviews.

Reviews were grouped using normalized text so that identical normalized reviews would not appear in both the training and validation portions of a fold. The folds were stratified by complaint theme.

The evaluation produced the following results:

Fold 1
- Training reviews: 479
- Testing reviews: 121
- Theme accuracy: 84.30%
- Sentiment accuracy: 81.82%

Fold 2
- Training reviews: 479
- Testing reviews: 121
- Theme accuracy: 91.74%
- Sentiment accuracy: 90.91%

Fold 3
- Training reviews: 484
- Testing reviews: 116
- Theme accuracy: 87.07%
- Sentiment accuracy: 87.07%

Fold 4
- Training reviews: 480
- Testing reviews: 120
- Theme accuracy: 90.00%
- Sentiment accuracy: 85.00%

Fold 5
- Training reviews: 478
- Testing reviews: 122
- Theme accuracy: 93.44%
- Sentiment accuracy: 82.79%

### Overall cross-validation results

Across all five folds, the final hybrid model achieved:

- Theme accuracy: 89.33%
- Sentiment accuracy: 85.50%
- Theme macro F1-score: 0.878
- Sentiment macro F1-score: 0.805

Theme classification was relatively consistent across the folds. Sentiment classification showed more variation, particularly in the fifth fold.

These figures are estimates from the supplied labelled dataset. They should not be treated as guaranteed results on the hidden evaluation data.

## 4. Error Analysis

After evaluating the final model, I examined its classification errors to understand which types of reviews were more difficult to predict.

### Theme classification

The class-wise results were:

- Late delivery: Precision 0.96, recall 0.90, F1-score 0.93.
- Cold food: Precision 0.94, recall 0.88, F1-score 0.91.
- Wrong item: Precision 0.85, recall 0.79, F1-score 0.82.
- Rude staff: Precision 0.85, recall 0.86, F1-score 0.86.
- Price: Precision 0.81, recall 0.89, F1-score 0.85.
- App issue: Precision 0.86, recall 0.83, F1-score 0.85.
- Other: Precision 0.93, recall 0.95, F1-score 0.94.

The model performed best on the `other`, `late_delivery`, and `cold_food` categories.

The `wrong_item` category was more difficult to classify. One reason is that some reviews mention more than one problem. For example, a customer might complain about missing food as well as a payment or app issue. In such cases, identifying the primary theme can be difficult.

### Sentiment classification

The sentiment results were:

- Positive: Precision 0.89, recall 0.84, F1-score 0.86.
- Negative: Precision 0.89, recall 0.93, F1-score 0.91.
- Neutral: Precision 0.67, recall 0.62, F1-score 0.64.

Negative sentiment was the easiest category for the model to identify.

Neutral sentiment was more challenging. Some reviews contain mild complaints or mixed opinions without expressing a clearly positive or negative feeling. Informal wording can also make their meaning difficult to determine.

### Main observations

Out of the 600 held-out predictions, 130 reviews had at least one incorrect theme or sentiment prediction.

Some recurring challenges were:

- Reviews containing multiple complaints.
- Hinglish and spelling variations.
- Sarcasm and informal expressions.
- Mixed positive and negative feedback.
- Neutral reviews containing mild criticism.

The dataset documentation also mentioned that approximately 3% of the supplied labels might be incorrect. I did not independently verify or correct all potentially incorrect labels, so this may have affected the evaluation results.

## 5. Duplicate Review Analysis

I checked the labelled reviews for repeated text. For this analysis, I normalized the review text by converting it to lowercase and removing non-alphanumeric characters.

This helped identify reviews that looked different because of punctuation, capitalization, or emojis but contained essentially the same text.

The grouped evaluation used normalized review text as its grouping key. This was important because placing identical normalized reviews in both training and testing data could make the model appear more accurate than it really is.

No duplicate groups with conflicting theme or sentiment labels were found.

Using grouped splitting makes the evaluation more meaningful because the model is tested on review text that is not simply repeated from its training data.

## 6. Analysis of Unlabelled Reviews

The dataset also contained 908 reviews without existing theme and sentiment labels.

I used the final hybrid classifier to generate predictions for these reviews. The purpose was to explore the types of feedback present in the unlabelled portion of the dataset.

### Predicted themes

The model classified the 908 reviews as follows:

- Other: 322 reviews
- Rude staff: 151 reviews
- Price: 121 reviews
- Late delivery: 94 reviews
- Wrong item: 76 reviews
- Cold food: 72 reviews
- App issue: 72 reviews

### Predicted sentiment

The sentiment predictions were:

- Negative: 540 reviews
- Neutral: 190 reviews
- Positive: 178 reviews

### What the predictions suggest

Negative sentiment accounts for approximately 59.5% of the model's predictions. The `other` category accounts for approximately 35.5% of predicted themes.

After `other`, rude staff and price were the most frequently predicted themes.

These results provide an overview of how the classifier interpreted the unlabelled reviews. However, the predictions have not been manually verified. They should not be treated as confirmed customer feedback statistics, and their accuracy cannot be calculated without actual labels.

7. Runtime and Cost

I benchmarked the final hybrid model on 1,508 reviews.

The total prediction time was 0.4302 seconds, with a processing speed of approximately 3,505 reviews per second. This works out to an estimated 0.2853 seconds per 1,000 reviews.

The benchmark measures warm inference time and does not include model training. Actual performance may vary depending on the hardware and execution environment.

The classifier runs locally and does not use external AI APIs, so there are no external API charges for classification.

8. Why I Selected the Final Model

I selected Linear SVM for theme classification and Logistic Regression for sentiment classification based on the cross-validation results.

Using Linear SVM for themes improved accuracy from 87.33% to 89.33%, while sentiment accuracy remained at 85.50%.

I chose this combination instead of using one algorithm for both tasks because the two classification tasks did not perform identically with the same model. The hybrid approach gave better overall results on the supplied labelled data.

9. Limitations and Possible Improvements

Although the final model performed well during evaluation, there are still areas where it can improve.

The main limitations are:

Difficulty identifying the primary complaint when a review contains multiple issues.

Variations in Hinglish, spelling, and informal language.

Sarcasm and expressions whose meaning depends on context.

Mixed positive and negative opinions.

Difficulty distinguishing neutral feedback from mild criticism.

Possible errors in the supplied labels.

If I had more time to develop the classifier, I would focus on reviewing ambiguous training examples, adding more representative examples for difficult categories, and improving its handling of informal and multilingual expressions.

I would also test the model on a larger independently labelled dataset. This would help determine whether the improvements are consistent beyond the supplied data.

I avoided adding too many individual correction rules because excessive special cases could make the classifier overfit the evaluation examples.

10. AI Use and Research Transparency

The optional external AI classification model was not used in this project.

AI assistance was used during development to understand the requirements, explore possible approaches, debug code, develop test ideas, review errors, and improve the documentation. I reviewed and tested the implementation locally.

All accuracy and F1-score results in this note come from the project's local evaluation scripts. The unlabelled-review distributions are model predictions, not verified labels. No hidden evaluation results or unverified accuracy claims are presented as measured results.