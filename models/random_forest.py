from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
accuracy_score,
confusion_matrix,
classification_report
)
import pandas as pd

def train_random_forest(X_train, y_train):

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model

def rf_make_predictions(model, X_test):

    predictions = model.predict(X_test)

    print("\n========== RANDOM FOREST PREDICTIONS ==========")
    print("First 10 predictions:")
    print(predictions[:10])

    return predictions


def rf_evaluate_model(y_test, y_pred):

    accuracy = accuracy_score(y_test, y_pred)

    print("\n========== RANDOM FOREST EVALUATION ==========")
    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        y_pred,
        labels=["Low Risk", "High Risk"]
    ))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

def show_feature_importance(model, feature_names):

    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n========== FEATURE IMPORTANCE ==========")
    print(importance_df.to_string(index=False))