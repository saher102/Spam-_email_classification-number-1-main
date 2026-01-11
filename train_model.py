from sklearn.naive_bayes import MultinomialNB
import joblib
from dataset_loader import load_dataset
from data_preprocessing import preprocess_data

def train_model():
    data = load_dataset()
    X_train_vec, X_test_vec, y_train, y_test, vectorizer = preprocess_data(data)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    joblib.dump(model, "spam_email_model.pkl")
    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

    print("Model trained and saved successfully")

if __name__ == "__main__":
    train_model()
