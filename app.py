import streamlit as st
import joblib
import os
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# -------------------------
# Page Config
# -------------------------
st.set_page_config(
    page_title="Spam Email Classifier",
    layout="centered"
)

# -------------------------
# Clean Professional CSS
# -------------------------
st.markdown("""
<style>
body, .main {
    background-color: #f9f9f9 !important;
    color: #111 !important;
    font-family: 'Segoe UI', sans-serif;
}

/* Card wrapper */
.card {
    background-color: #fff !important;
    padding: 25px 30px;
    border-radius: 12px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    margin-bottom: 20px;
}

/* Textarea inside card */
textarea, .stTextArea>div>textarea {
    background-color: #f1f1f1 !important;
    color: #111 !important;
    border-radius: 10px !important;
    border: 1px solid #cbd5e1 !important;
    padding: 12px !important;
    font-size: 14px;
    width: 100%;
}

/* Button style */
.stButton>button {
    background-color: #3b82f6 !important;
    color: white !important;
    border-radius: 10px !important;
    width: 100%;
    height: 45px;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #2563eb !important;
}

/* Footer */
footer {
    color: #6b7280 !important;
    text-align: center;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------
# Header
# -------------------------
st.markdown("<h1 style='text-align:center;'>📧 Spam Email Classification System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Clean & Professional UI | ML Based</p>", unsafe_allow_html=True)

# -------------------------
# File paths
# -------------------------
MODEL_FILE = "spam_email_model.pkl"
VECT_FILE = "tfidf_vectorizer.pkl"

# -------------------------
# Email validation
# -------------------------
def is_valid_email(text):
    pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    return re.search(pattern, text)

# -------------------------
# Load dataset
# -------------------------
@st.cache_data
def load_dataset():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    data = pd.read_csv(url, sep="\t", names=["label","message"])
    data["label"] = data["label"].map({"ham":0,"spam":1})
    return data

# -------------------------
# Train model
# -------------------------
def train_model():
    data = load_dataset()
    X_train, _, y_train, _ = train_test_split(data["message"], data["label"], test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECT_FILE)
    return model, vectorizer

# -------------------------
# Load or train model
# -------------------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(VECT_FILE):
    st.info("🔄 Training model for first time, please wait...")
    model, vectorizer = train_model()
    st.success("✅ Model trained successfully!")
else:
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECT_FILE)

# -------------------------
# Spam keywords
# -------------------------
spam_keywords = ["win","free","click","offer","urgent","money","prize","claim","lottery","bonus"]

# -------------------------
# Input Card
# -------------------------
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.subheader("✉️ Enter Email Text")
email_text = st.text_area("", height=180, placeholder="Example: user@gmail.com Congratulations! You won a prize")
check = st.button("Check Email")
st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# Prediction
# -------------------------
if check:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    if email_text.strip() == "":
        st.warning("⚠️ Please enter email text")
    elif not is_valid_email(email_text):
        st.error("❌ Invalid Email Format! Include a valid email address.")
    else:
        keyword_found = any(word in email_text.lower() for word in spam_keywords)
        email_vec = vectorizer.transform([email_text])
        probabilities = model.predict_proba(email_vec)[0]
        ham_prob = probabilities[0]*100
        spam_prob = probabilities[1]*100

        st.write(f"🔍 Real (Ham) Confidence: **{ham_prob:.2f}%**")
        st.write(f"🔍 Spam Confidence: **{spam_prob:.2f}%**")

        if keyword_found and spam_prob>40:
            st.error("❌ Spam / Fake Email (Keyword + ML detected)")
        elif spam_prob>60:
            st.error("❌ Spam / Fake Email")
        else:
            st.success("✅ Real Email")
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Machine Learning Project | Spam Email Classification | Clean & Professional UI")
