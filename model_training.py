import pandas as pd
import re
import string
import pickle
import nltk

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report

from lightgbm import LGBMClassifier

nltk.download('stopwords')

# =====================
# Load Dataset
# =====================

df = pd.read_csv("news.csv")

# =====================
# Text Preprocessing
# =====================

stop_words = set(stopwords.words("english"))

def preprocess_text(text):

    text = str(text).lower()

    # remove urls
    text = re.sub(r'http\S+|www\S+', '', text)

    # remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # remove numbers
    text = re.sub(r'\d+', '', text)

    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # remove stopwords
    words = [
        word for word in text.split()
        if word not in stop_words
    ]

    return " ".join(words)

df["text"] = df["text"].apply(preprocess_text)

# =====================
# Encode Labels
# fake = 0
# true = 1
# =====================

label_mapping = {
    "fake": 0,
    "true": 1
}

df["label"] = df["label"].map(label_mapping)

# =====================
# Features & Target
# =====================

X = df["text"]
y = df["label"]

# =====================
# TF-IDF
# =====================

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1,2)
)

X = vectorizer.fit_transform(X)

# =====================
# Train Test Split
# =====================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================
# LightGBM Model
# =====================

model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42
)

model.fit(X_train, y_train)

# =====================
# Evaluation
# =====================

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

print(f"\nAccuracy: {accuracy:.4f}\n")

print(classification_report(
    y_test,
    pred
))

# =====================
# Save Files
# =====================

pickle.dump(
    model,
    open("model.pkl", "wb")
)

pickle.dump(
    vectorizer,
    open("vectorizer.pkl", "wb")
)

print("Model Saved Successfully")