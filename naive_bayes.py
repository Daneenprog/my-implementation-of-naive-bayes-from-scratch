"""
Bernoulli and Multinomial Naive Bayes classifiers, built from scratch in
log-space to avoid numerical underflow on longer documents.

Bernoulli NB is used for the Golf dataset (binary/categorical features:
should you play golf given the weather).
Multinomial NB is used for 20 Newsgroups text classification, on top of a
custom Bag-of-Words vectorizer (also written from scratch, no
CountVectorizer).
"""

import numpy as np


class BernoulliNaiveBayes:
    """Naive Bayes for binary/categorical features (e.g. one-hot encoded
    tabular data). Models P(feature=1 | class) directly and its complement,
    all in log-space."""

    def __init__(self):
        self.class_log_priors = {}
        self.feature_log_probs = {}
        self.feature_log_neg_probs = {}
        self.classes = []

    def fit(self, X_train, y_train):
        n_samples, n_features = X_train.shape
        self.classes = np.unique(y_train)

        for c in self.classes:
            X_c = X_train[y_train == c]
            n_c = X_c.shape[0]

            self.class_log_priors[c] = np.log(n_c / n_samples)

            # Laplace smoothing so no feature ever gets probability zero
            counts = X_c.sum(axis=0)
            p1 = (counts + 1) / (n_c + 2)
            p0 = 1 - p1

            self.feature_log_probs[c] = np.log(p1)
            self.feature_log_neg_probs[c] = np.log(p0)

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            scores = {}
            for c in self.classes:
                score = self.class_log_priors[c]
                score += np.sum(
                    x * self.feature_log_probs[c] + (1 - x) * self.feature_log_neg_probs[c]
                )
                scores[c] = score
            predictions.append(max(scores, key=scores.get))
        return np.array(predictions)


class BagOfWords:
    """A minimal Bag-of-Words vectorizer, capped at a max vocabulary size
    (kept the most frequent words), written without sklearn's
    CountVectorizer so the full text-to-vector pipeline is transparent."""

    def __init__(self):
        self.vocab = []
        self.word_to_idx = {}

    def fit(self, sentences, max_vocab=2000):
        word_counts = {}
        for sentence in sentences:
            for word in sentence.split():
                word_counts[word] = word_counts.get(word, 0) + 1

        sorted_words = sorted(word_counts, key=word_counts.get, reverse=True)
        self.vocab = sorted_words[:max_vocab]
        self.word_to_idx = {word: idx for idx, word in enumerate(self.vocab)}

    def vectorize(self, sentence):
        vector = np.zeros(len(self.vocab))
        for word in sentence.split():
            if word in self.word_to_idx:
                vector[self.word_to_idx[word]] += 1
        return vector


class MultinomialNaiveBayes:
    """Naive Bayes for word-count features, the standard choice for text
    classification. Models each class as a distribution over word
    frequencies rather than binary presence/absence."""

    def __init__(self):
        self.class_log_priors = {}
        self.feature_log_probs = {}
        self.classes = []

    def fit(self, X_train, y_train):
        n_samples, vocab_size = X_train.shape
        self.classes = np.unique(y_train)

        for c in self.classes:
            X_c = X_train[y_train == c]
            n_c = X_c.shape[0]

            self.class_log_priors[c] = np.log(n_c / n_samples)

            word_counts = X_c.sum(axis=0)
            total_words = word_counts.sum()

            # Laplace smoothing over the vocabulary
            self.feature_log_probs[c] = np.log(
                (word_counts + 1) / (total_words + vocab_size)
            )

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            scores = {
                c: self.class_log_priors[c] + np.dot(x, self.feature_log_probs[c])
                for c in self.classes
            }
            predictions.append(max(scores, key=scores.get))
        return np.array(predictions)
