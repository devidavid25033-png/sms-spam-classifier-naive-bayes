# SMS Spam Classification using Binary Naive Bayes

A machine learning project implementing a Binary Naive Bayes classifier from scratch in R to classify SMS messages as Spam or Ham.

## Dataset

UCI SMS Spam Collection

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

- Total messages: 5,574
- Ham: 4,827
- Spam: 747

## Implementation

- Text preprocessing and tokenization
- Vocabulary construction
- Prior probability calculation
- Binary word-presence likelihood estimation
- Laplace smoothing
- Log-posterior scoring
- Spam/Ham prediction
- Accuracy and confusion matrix
- Top 10 spam-indicative and ham-indicative words

## Model Evaluation

- Training/testing split: 80/20
- Reported test accuracy: 97.04%

## Technologies

- R
- Machine Learning
- Probability and Statistics
- Naive Bayes

## How to Run

Keep `SMSSpamCollection` in the same directory as the R script.

Run in R:

```r
source("2503304_nb.R")
```

## Academic Project

CS230/CS561 - Binary Naive Bayes Classifier.
