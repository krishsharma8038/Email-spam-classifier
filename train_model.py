"""
Train script for Email Spam/Ham classifier (BOW + Logistic Regression).
Run this ONCE locally (needs mail_data.csv) to produce:
  model.pkl, vectorizer.pkl, label_encoder.pkl
These files get committed to GitHub along with app.py.
"""

import pandas as pd
import joblib
import nltk
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Download NLTK data (safe to call every time — skips if already present)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# 1. Load data
df = pd.read_csv("mail_data.csv")

# 2. Clean
df.drop_duplicates(inplace=True)

# 3. Encode target
label_encoder = LabelEncoder()
df["Category"] = label_encoder.fit_transform(df["Category"])  # ham=0, spam=1

# 4. Text preprocessing
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = str(text).lower()
    words = text.split()
    words = [lemmatizer.lemmatize(word, pos="v") for word in words if word not in stop_words]
    return " ".join(words)

df["email"] = df["Message"].apply(preprocess_text)

# 5. Train/test split
x = df["email"]
y = df["Category"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.1, random_state=42, stratify=y
)

# 6. Vectorize (Bag of Words)
vectorizer = CountVectorizer(max_features=200, binary=True)
x_train_vector = vectorizer.fit_transform(x_train)
x_test_vector = vectorizer.transform(x_test)

# 7. Train model
model = LogisticRegression(max_iter=10000)
model.fit(x_train_vector, y_train)

# 8. Evaluate
y_pred = model.predict(x_test_vector)
print("Test accuracy:", accuracy_score(y_test, y_pred))

# 9. Save everything the app needs
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("Saved: model.pkl, vectorizer.pkl, label_encoder.pkl")
