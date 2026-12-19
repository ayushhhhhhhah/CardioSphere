from src.data_loader import load_data
from src.eda import perform_eda
from src.preprocessing import (
    separate_features_target,
    encode_categorical_features,
    split_data,
    scale_features
)
from models.logistic_regression import (
    train_logistic_regression,
    make_predictions,
    evaluate_model
)
from models.random_forest import (
    train_random_forest,
    rf_make_predictions,
    rf_evaluate_model,
    show_feature_importance
)



def main():

    print("Welcome to CardioSphere!")

    df = load_data()

    if df is not None:

        perform_eda(df)

        X, y = separate_features_target(df)

        X = encode_categorical_features(X)

        X_train, X_test, y_train, y_test = split_data(X, y)
        X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

        model = train_logistic_regression(
            X_train_scaled,
            y_train
        )
        y_pred = make_predictions(model, X_test_scaled)

        evaluate_model(y_test, y_pred)

        # Random Forest

        rf_model = train_random_forest(X_train, y_train)

        rf_predictions = rf_make_predictions(rf_model, X_test)

        rf_evaluate_model(y_test, rf_predictions)
        show_feature_importance(
            rf_model,
            X_train.columns
        )

if __name__ == "__main__":
    main()