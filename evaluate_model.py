import joblib
from sklearn.metrics import accuracy_score, classification_report
from dataset_loader import load_dataset
from data_preprocessing import preprocess_data

def evaluate_model():
    data = load_dataset()
    X_train_vec, X_test_vec, y_train, y_test, vectorizer = preprocess_data(data)

    model = joblib.load("spam_email_model.pkl")
    predictions = model.predict(X_test_vec)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions))

if __name__ == "__main__":
    evaluate_model()
