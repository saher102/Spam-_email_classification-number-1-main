import joblib

def predict_email(email_text):
    model = joblib.load("spam_email_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    email_vec = vectorizer.transform([email_text])
    prediction = model.predict(email_vec)

    if prediction[0] == 1:
        print("Spam / Fake Email")
    else:
        print("Real Email")

if __name__ == "__main__":
    email = input("Enter email text: ")
    predict_email(email)
