# src/preprocess.py
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import pandas as pd
import csv

@dataclass
class Splits:
    X_train: any
    X_dev: any
    X_test: any
    y_train: any
    y_dev: any
    y_test: any
    vectorizer: any

def _normalize_columns(df):
    df.columns = [c.strip().lower() for c in df.columns]
    if df.shape[1] == 2 and "label" not in df.columns:
        df.columns = ["label", "text"]
    return df

def load_and_split(csv_path="../data/raw/sms_spam.tsv", use_tfidf=False, ngram=(1,1),
                   max_features=20000, seed=42):
    """
    Loads the dataset (CSV or TSV), splits into train/dev/test,
    and vectorizes text using Count or TF-IDF.
    """

    # --- Detect delimiter automatically ---
    with open(csv_path, encoding="utf-8") as f:
        sample = f.read(1024)
        f.seek(0)
        if "\t" in sample:
            sep = "\t"
        elif ";" in sample:
            sep = ";"
        else:
            sep = ","
        df = pd.read_csv(f, sep=sep, encoding="utf-8", names=["label", "text"])

    # --- Normalize columns ---
    df = _normalize_columns(df)

    # --- Create label array ---
    y = (df["label"].astype(str).str.lower() == "spam").astype(int).values
    X_text = df["text"].astype(str).values

    # --- Split data ---
    X_train_text, X_temp, y_train, y_temp = train_test_split(
        X_text, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_dev_text, X_test_text, y_dev, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    # --- Vectorize ---
    Vec = TfidfVectorizer if use_tfidf else CountVectorizer
    vectorizer = Vec(lowercase=True, ngram_range=ngram, max_features=max_features)
    X_train = vectorizer.fit_transform(X_train_text)
    X_dev = vectorizer.transform(X_dev_text)
    X_test = vectorizer.transform(X_test_text)

    return Splits(X_train, X_dev, X_test, y_train, y_dev, y_test, vectorizer)
