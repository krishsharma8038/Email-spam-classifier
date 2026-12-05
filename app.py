"""
Streamlit app for Email Spam/Ham classifier.
Loads model.pkl, vectorizer.pkl, label_encoder.pkl (from train_model.py)
"""

import streamlit as st
import joblib
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

st.set_page_config(page_title="Email Spam Classifier", page_icon="📧")

@st.cache_resource
def load_artifacts():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return model, vectorizer, label_encoder

model, vectorizer, label_encoder = load_artifacts()

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = str(text).lower()
    words = text.split()
    words = [lemmatizer.lemmatize(word, pos="v") for word in words if word not in stop_words]
    return " ".join(words)

st.title("📧 Email Spam / Ham Classifier")
st.caption("Bag-of-Words + Logistic Regression")

email_text = st.text_area("Paste the email/message text here:", height=150)

if st.button("Classify"):
    if not email_text.strip():
        st.warning("Please enter some text first.")
    else:
        clean_text = preprocess_text(email_text)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]
        label = label_encoder.inverse_transform([prediction])[0]

        if label == "spam":
            st.error(f"🚨 This looks like: **SPAM**")
        else:
            st.success(f"✅ This looks like: **HAM** (not spam)")
