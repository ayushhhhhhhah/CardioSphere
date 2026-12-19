from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)

    print("\n========== LOGISTIC REGRESSION ==========")
    print("Model training completed!")

    return model

def make_predictions(model, X_test):

    predictions = model.predict(X_test)

    print("\n========== MODEL PREDICTIONS ==========")
    print("First 10 predictions:")
    print(predictions[:10])

    return predictions

def evaluate_model(y_test, y_pred):

    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["Low Risk", "High Risk"]
    )

    report = classification_report(y_test, y_pred)

    print("\n========== MODEL EVALUATION ==========")

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)