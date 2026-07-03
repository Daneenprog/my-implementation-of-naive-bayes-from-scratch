# Naive Bayes From Scratch: Text and Tabular Classification

Both major Naive Bayes variants (Bernoulli and Multinomial) built from scratch in log-space, plus a Bag-of-Words vectorizer I wrote myself instead of using `CountVectorizer`. Tested on two very different problems: a small tabular dataset (should you play golf given the weather) and a 10,000-document text classification task (20 Newsgroups), then benchmarked against scikit-learn to check my implementations actually hold up.

## Why log-space

Naive Bayes multiplies a lot of small probabilities together, and on a document with hundreds of words that product underflows to zero fast. Every score in this implementation is computed as a sum of log-probabilities instead, which is the standard fix and also just cleaner to reason about.

## Part 1: Golf dataset, Bernoulli Naive Bayes

The Golf dataset is small and every feature is categorical (outlook, humidity, windy, and so on), one-hot encoded into binary features. Bernoulli NB is the right fit here because it explicitly models both "feature present" and "feature absent" probabilities, which matters when most features are one-hot.

## Part 2: 20 Newsgroups, Multinomial Naive Bayes

Five newsgroups (baseball, space, Middle East politics, computer graphics, medicine), around 10,000 documents total. Before any modeling, the text goes through a cleaning pipeline I wrote in `text_preprocessing.py`:

- strip email headers (From, Subject, Organization, and so on)
- strip URLs and email addresses
- strip punctuation and lowercase everything
- drop stopwords and very short tokens

Then `BagOfWords` in `naive_bayes.py` builds a 2,000-word vocabulary from the most frequent terms and vectorizes each document as word counts. Multinomial NB works on those counts directly, since it's built to model frequency data rather than binary presence/absence.

## Text generation

As a sanity check on what each class actually learned, `evaluate.py` includes a Shannon-style generator: sample words from a trained class's word distribution and see if the output reads like that topic. It usually does, baseball-flavored words come out of the baseball class, space-flavored words out of the space class, which is a decent gut check that the model learned something real rather than overfitting to noise.

## Results

Both from-scratch implementations are benchmarked directly against `sklearn.naive_bayes.BernoulliNB` and `MultinomialNB` on identical train/test splits, reported as accuracy, precision, recall, and F1.

## Running it

```bash
pip install numpy pandas scikit-learn matplotlib
```

You'll need `golf_data.csv`, `english_stopwords.txt`, and the five newsgroup `.txt` files in a `pa1_resources/` folder (20 Newsgroups dataset, standard Kaggle version). Then:

```bash
python evaluate.py
```

## Tech

Python, NumPy, pandas, scikit-learn (for benchmarking), Matplotlib
