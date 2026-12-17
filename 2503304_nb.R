# =====================================================================
# CS230/561 Project: Binary Naive Bayes (SMS spam)
# Name: <Devi David Johnson>          Roll No.: <2503304>
# Save this file as <rollno>_nb.R and submit it (single .R file).
# =====================================================================
#
# INSTRUCTIONS (do not delete)
# - Keep all function names, arguments and object names unchanged:
#     preprocess_text, build_vocab, compute_priors, compute_likelihoods,
#     score_message, predict_nb, tokens, labels, train_idx, test_idx,
#     acc, cm, example_preds, top_spam, top_ham
#   They are auto-graded.
# - Do not change set.seed(230) or the 80/20 split code.
# - Use alpha = 1 unless told otherwise.
# - Put SMSSpamCollection in the same folder as this file. Use R 4.x so the
#   split is reproducible.
# - Write your own code; do not use packages that implement Naive Bayes
#   (for example e1071, naivebayes).
# - The script must run top to bottom without errors:
#     source("<rollno>_nb.R")
# - Explanations, results and the summary are written as comments.
#
# GRADING RUBRIC (60 points)
#   1. Data preprocessing
#        Text cleaning and tokenization (preprocess_text) ........ 10
#        Train/test split (unchanged seed, 80/20, disjoint) ....... 5
#   2. Binary Naive Bayes implementation
#        Prior computation (compute_priors) ....................... 5
#        Likelihood estimation (compute_likelihoods) .............. 10
#        Log-posterior scoring (score_message, predict_nb) ........ 10
#   3. Evaluation and results
#        Accuracy (acc) ........................................... 5
#        Confusion matrix (cm, 2x2, spam/ham) ..................... 5
#        SMS test cases (example_preds) ........................... 5
#   4. Analysis and summary
#        Top-10 words (top_spam, top_ham) and discussion .......... 5
#   Total ........................................................ 60
# =====================================================================


# =====================================================================
# 1. Data loading and preprocessing
# =====================================================================
# Preprocessing rule (follow exactly):
#   1. Replace non-ASCII characters with a space.
#   2. Convert to lowercase.
#   3. Delete punctuation (replace with the empty string, not a space).
#   4. Split on whitespace and drop empty tokens.
# Examples: "Win FREE tickets now!!!" -> "win" "free" "tickets" "now"
#           "don't" -> "dont"      "rate)T&C's" -> "ratetcs"

# Input: one SMS string. Output: character vector of tokens (rule above).

preprocess_text <- function(text) {
  text <- iconv(text, from = "UTF-8", to = "ASCII", sub = " ")
  text <- tolower(text)
  text <- gsub("[[:punct:]]", "", text)
  
  tokens <- strsplit(text, "\\s+")[[1]]
  tokens <- tokens[nzchar(tokens)]
  
  return(tokens)
}


# The file is tab-separated with no header: label <TAB> text.
# quote = "" is required (messages contain ' and " characters).
sms <- read.delim("SMSSpamCollection", header = FALSE, sep = "\t",
                  col.names = c("label", "text"), quote = "",
                  stringsAsFactors = FALSE)
stopifnot(nrow(sms) == 5574, all(sms$label %in% c("ham", "spam")))
print(table(sms$label))   # expect ham 4827, spam 747

tokens <- lapply(sms$text, preprocess_text)   # list of character vectors
labels <- sms$label                           # "ham" / "spam"

set.seed(230)                                 # DO NOT CHANGE
train_idx <- sample(seq_along(labels), size = floor(0.8 * length(labels)))  # DO NOT CHANGE
test_idx  <- setdiff(seq_along(labels), train_idx)

# EXPLANATION: Each SMS was converted to ASCII (non-ASCII characters become a
# space), lowercased, stripped of all punctuation (deleted, not replaced by a
# space, so "don't" becomes "dont") and split on whitespace into tokens. The
# 5,574 messages were shuffled with set.seed(230) and split 80/20 into 4,459
# training and 1,115 disjoint test messages; the vocabulary (8,401 words) is
# built from the training messages only, so no test information leaks in.


# =====================================================================
# 2. Binary Naive Bayes (from scratch)
# =====================================================================

# Vocabulary: unique tokens in the TRAINING documents only (character vector).

build_vocab <- function(train_tokens) {
  all_words <- unlist(train_tokens, use.names = FALSE)
  
  vocab <- unique(all_words)
  
  return(vocab)
}


# Named numeric vector of P(C); names = class labels ("ham", "spam").

compute_priors <- function(train_labels) {
  class_counts <- table(
    factor(train_labels, levels = c("ham", "spam"))
  )
  
  priors <- class_counts / length(train_labels)
  
  return(priors)
}


# Matrix |V| x |classes|; rownames = vocab, colnames = classes.
# Entry = (#docs in class containing w + alpha) / (#docs in class + 2*alpha)
# Count a word at most once per document (presence, not frequency).

compute_likelihoods <- function(train_tokens, train_labels,
                                vocab, alpha = 1) {
  
  classes <- c("ham", "spam")
  
  # Create a matrix: words in rows, classes in columns
  lik <- matrix(
    0,
    nrow = length(vocab),
    ncol = length(classes),
    dimnames = list(vocab, classes)
  )
  
  for (cl in classes) {
    
    # Select messages belonging to this class
    class_docs <- train_tokens[train_labels == cl]
    n_class <- length(class_docs)
    
    # Count each word once per document
    word_counts <- vapply(vocab, function(word) {
      sum(vapply(class_docs, function(doc) {
        word %in% doc
      }, logical(1)))
    }, numeric(1))
    
    # Calculate Laplace-smoothed likelihoods
    lik[, cl] <- (word_counts + alpha) /
      (n_class + 2 * alpha)
  }
  
  return(lik)
}


# Named numeric vector of log-scores, one per class:
#   log P(C) + sum over w in V of [ I(w) log P(w|C) + (1 - I(w)) log(1 - P(w|C)) ]
# Words not in the vocabulary are ignored.

score_message <- function(msg_tokens, priors, lik, vocab) {
  
  # Identify vocabulary words present in the message
  present <- vocab %in% msg_tokens
  
  # Store one score for each class
  scores <- numeric(length(priors))
  names(scores) <- names(priors)
  
  for (cl in names(priors)) {
    p <- lik[, cl]
    
    # Account for both present and absent words
    word_scores <- ifelse(
      present,
      log(p),
      log1p(-p)
    )
    
    # Add the prior probability in log form
    scores[cl] <- log(priors[cl]) + sum(word_scores)
  }
  
  return(scores)
}

# Character vector of predicted classes (argmax of score_message), one per message.

predict_nb <- function(token_list, priors, lik, vocab) {
  
  predictions <- vapply(token_list, function(msg_tokens) {
    
    # Calculate scores for this message
    scores <- score_message(
      msg_tokens, priors, lik, vocab
    )
    
    # Select the class with the highest score
    predicted_class <- names(scores)[which.max(scores)]
    
    return(predicted_class)
    
  }, character(1))
  
  return(predictions)
}




# =====================================================================
# 3. Training and evaluation
# =====================================================================
vocab  <- build_vocab(tokens[train_idx])
priors <- compute_priors(labels[train_idx])
lik    <- compute_likelihoods(tokens[train_idx], labels[train_idx], vocab, alpha = 1)

test_pred <- predict_nb(tokens[test_idx], priors, lik, vocab)

# Calculate accuracy on the test set
acc <- mean(test_pred == labels[test_idx])

# Create confusion matrix: rows = actual, columns = predicted
cm <- table(
  Actual = factor(
    labels[test_idx],
    levels = c("ham", "spam")
  ),
  Predicted = factor(
    test_pred,
    levels = c("ham", "spam")
  )
)

print(acc)
print(cm)

example_msgs <- c("Win free tickets now!!!", "Are you coming to the meeting?",
                  "URGENT! You won $1000", "See you tomorrow at lunch")

# Predict the four example messages
example_tokens <- lapply(example_msgs, preprocess_text)
example_preds <- predict_nb(example_tokens, priors, lik, vocab)

print(data.frame(message = example_msgs, predicted = example_preds))

# RESULTS: Test accuracy is about 0.9704 (1082 of 1115 messages correct).
# The confusion matrix shows 0 false positives (no ham was flagged as spam) and
# 33 false negatives (spam missed), i.e. spam precision 100% and spam recall
# 122/155 = 78.7%; the classifier is cautious and errs only toward ham.
# Of the four example messages, "Are you coming to the meeting?" and "See you
# tomorrow at lunch" were correctly predicted ham, but "Win free tickets
# now!!!" and "URGENT! You won $1000" were also predicted ham, so only 2 of 4
# matched the expected labels (see the discussion in section 4 for why).


# =====================================================================
# 4. Analysis and summary
# =====================================================================
# Ranking rule: rank words by the log-odds
#   log P(w | spam) - log P(w | ham)   computed from `lik`.
# top_spam = the 10 largest values; top_ham = the 10 smallest (most negative).
# Both must be named numeric vectors (names = words).
log_odds <- log(lik[, "spam"]) - log(lik[, "ham"])
top_spam <- sort(log_odds, decreasing = TRUE)[1:10]
top_ham  <- sort(log_odds, decreasing = FALSE)[1:10]
print(top_spam); print(top_ham)

# DISCUSSION:
# The strongest spam words are promotional and prize-related ("claim", "prize",
# "won", "guaranteed") plus amounts and numbers ("1000", "500", "150", "150ppm")
# and service words such as "tone" and "18", while the strongest ham words are
# informal, conversational ones ("lor", "da", "he", "she", "thats", "ill",
# "later", "happy"); "ltgt" appears as a token associated with the <#> placeholder in
# the data. A limitation of the model is that it treats every vocabulary word
# as an independent feature and, in the presence-based form, multiplies in a
# factor for each of the ~8,400 words that are ABSENT too: for "Win free
# tickets now!!!" the absent words cost spam about -37.2 in log-score versus
# about -15.3 for ham, which outweighs the evidence from the words that are
# present, so this short message (and "URGENT! You won $1000") is labelled ham.
# To improve the classifier I would limit the vocabulary to frequent or
# informative words (or use the multinomial/count model for present words
# only), and tune alpha or the decision threshold on a validation set to
# increase spam recall.