import streamlit as st
import pickle
import re
import string

from nltk.corpus import stopwords

# =====================
# Load Saved Files
# =====================

model = pickle.load(
    open("model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

stop_words = set(stopwords.words('english'))

# =====================
# Preprocessing
# =====================

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(
        r'http\S+|www\S+',
        '',
        text
    )

    text = text.translate(
        str.maketrans(
            '',
            '',
            string.punctuation
        )
    )

    text = re.sub(
        r'\d+',
        '',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    ).strip()

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# =====================
# UI
# =====================

st.title("📰 Fake News Detection")

st.write(
    "Enter any news article and check whether it is Fake or True."
)

news_text = st.text_area(
    "Enter News Text"
)

if st.button("Predict"):

    if news_text.strip() == "":

        st.warning(
            "Please enter news text."
        )

    else:

        processed_text = preprocess_text(
            news_text
        )

        vector_input = vectorizer.transform(
            [processed_text]
        )

        prediction = model.predict(
            vector_input
        )[0]

        if prediction == "fake":

            st.error(
                "🚨 Fake News"
            )

        else:

            st.success(
                "✅ True News"
            )