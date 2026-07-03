"""
Text cleaning pipeline for the 20 Newsgroups dataset, built without any
NLP library. Strips email headers, URLs, email addresses, punctuation, and
stopwords before the text goes into the Bag-of-Words vectorizer.
"""

import os
import re


def load_newsgroup_files(dataset_dir, selected_groups):
    """Parse raw 20 Newsgroups .txt files into a list of (text, label) tuples.

    Each source file contains multiple documents delimited by 'Newsgroup: '
    headers; this pulls out the message body (everything after the
    Subject: line) for every document in each selected group.
    """
    all_docs = []
    for group in selected_groups:
        filepath = os.path.join(dataset_dir, f"{group}.txt")
        if not os.path.exists(filepath):
            print(f"WARNING: file not found: {filepath}")
            continue

        with open(filepath, encoding="latin-1") as f:
            content = f.read()

        raw_docs = content.split("Newsgroup: ")
        docs = []
        for raw_doc in raw_docs[1:]:
            lines = raw_doc.strip().split("\n")
            newsgroup = lines[0].strip()

            body_start = 0
            for idx, line in enumerate(lines):
                if line.startswith("Subject:"):
                    body_start = idx + 1
                    break

            body = "\n".join(lines[body_start:]).strip()
            if len(body) > 20:  # skip near-empty documents
                docs.append((body, newsgroup))

        all_docs.extend(docs)
        print(f"Loaded {len(docs)} documents from {group}")

    return all_docs


def load_stopwords(path):
    with open(path, "r") as f:
        return set(f.read().splitlines())


def preprocess_text(text, stopwords):
    """
    Cleans a single document:
      1. drop email header lines (From:, Subject:, Organization:, ...)
      2. strip URLs and email addresses
      3. strip punctuation, lowercase
      4. drop stopwords and very short tokens
    """
    header_prefixes = (
        "From:", "Subject:", "Organization:", "Lines:", "Path:",
        "Nntp-Posting-Host:", "Message-ID:", "References:",
        "Distribution:", "Keywords:",
    )
    lines = text.split("\n")
    lines = [line for line in lines if not line.strip().startswith(header_prefixes)]
    text = " ".join(lines)

    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = text.lower()

    tokens = text.split()
    tokens = [t for t in tokens if t not in stopwords and len(t) > 2]

    return " ".join(tokens)
