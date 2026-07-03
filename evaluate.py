"""
Trains and evaluates both Naive Bayes variants, then benchmarks the
from-scratch implementations against scikit-learn on the same splits.

Golf dataset -> BernoulliNaiveBayes (small, categorical, one-hot encoded)
20 Newsgroups -> MultinomialNaiveBayes (~10k documents, custom Bag-of-Words)

Also includes a Shannon-style text generator: sample words from a trained
class's word distribution to see what "typical" text for that class looks
like, and plots the top words per class.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

from naive_bayes import BagOfWords, BernoulliNaiveBayes, MultinomialNaiveBayes
from text_preprocessing import load_newsgroup_files, load_stopwords, preprocess_text

DATASET_DIR = "pa1_resources"
SELECTED_GROUPS = [
    "rec.sport.baseball", "sci.space", "talk.politics.mideast",
    "comp.graphics", "sci.med",
]


def report(name, y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    print(f"\n{name}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-score : {f1:.4f}")


def run_golf(golf_csv):
    print("=== Golf dataset: Bernoulli Naive Bayes ===")
    golf_df = pd.read_csv(golf_csv)
    golf_target = golf_df["Play"]
    golf_features = golf_df.drop(columns=["Play"])
    golf_encoded = pd.get_dummies(golf_features)

    X = golf_encoded.values.astype(float)
    y = golf_target.values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scratch = BernoulliNaiveBayes()
    scratch.fit(X_train, y_train)
    y_pred_scratch = scratch.predict(X_test)
    report("From-scratch BernoulliNB", y_test, y_pred_scratch)

    sk_model = BernoulliNB()
    sk_model.fit(X_train, y_train)
    y_pred_sklearn = sk_model.predict(X_test)
    report("scikit-learn BernoulliNB", y_test, y_pred_sklearn)


def run_newsgroups(dataset_dir):
    print("\n=== 20 Newsgroups: Multinomial Naive Bayes ===")
    docs = load_newsgroup_files(dataset_dir, SELECTED_GROUPS)
    news_df = pd.DataFrame(docs, columns=["text", "newsgroup"])
    print(f"Total documents: {len(news_df)}")

    stopwords = load_stopwords(f"{dataset_dir}/english_stopwords.txt")
    news_df["clean_text"] = news_df["text"].apply(lambda t: preprocess_text(t, stopwords))

    X = news_df["clean_text"].values
    y = news_df["newsgroup"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    bow = BagOfWords()
    bow.fit(X_train, max_vocab=2000)
    print(f"Vocabulary size: {len(bow.vocab)}")

    X_train_vec = np.array([bow.vectorize(s) for s in X_train])
    X_test_vec = np.array([bow.vectorize(s) for s in X_test])

    scratch = MultinomialNaiveBayes()
    scratch.fit(X_train_vec, y_train)
    y_pred_scratch = scratch.predict(X_test_vec)
    report("From-scratch MultinomialNB", y_test, y_pred_scratch)

    sk_model = MultinomialNB()
    sk_model.fit(X_train_vec, y_train)
    y_pred_sklearn = sk_model.predict(X_test_vec)
    report("scikit-learn MultinomialNB", y_test, y_pred_sklearn)

    generate_class_text(sk_model, bow.vocab)


def shannon_generate(model, vocab, label_idx, n_words=10):
    """Sample words for a class according to its learned word distribution
    (a Shannon-style approximation of what 'typical' text for that class
    looks like)."""
    log_probs = model.feature_log_prob_[label_idx]
    probs = np.exp(log_probs)
    probs /= probs.sum()
    sampled_idx = np.random.choice(len(vocab), size=n_words, p=probs)
    return [vocab[i] for i in sampled_idx], probs


def generate_class_text(sk_model, vocab):
    print("\nSampled words per class:")
    for idx, cls in enumerate(sk_model.classes_):
        words, _ = shannon_generate(sk_model, vocab, idx, n_words=10)
        print(f"  {cls}: {' '.join(words)}")

    class_name = sk_model.classes_[0]
    log_probs = sk_model.feature_log_prob_[0]
    probs = np.exp(log_probs)
    probs /= probs.sum()

    top10 = np.argsort(probs)[-10:][::-1]
    top_words = [vocab[i] for i in top10]
    top_probs = probs[top10]

    plt.figure(figsize=(8, 4))
    plt.bar(top_words, top_probs)
    plt.title(f"Top 10 words for: {class_name}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("top_words_per_class.png")
    print("Saved top_words_per_class.png")


if __name__ == "__main__":
    run_golf(f"{DATASET_DIR}/golf_data.csv")
    run_newsgroups(DATASET_DIR)
