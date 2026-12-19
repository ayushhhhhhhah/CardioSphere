import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler


def separate_features_target(df):

    X = df.drop(columns=["risk_category", "patient_id", "heart_rate_range"], errors="ignore")

    y = df["risk_category"]

    print("\n========== FEATURE AND TARGET SEPARATION ==========")

    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nTarget distribution:")
    print(y.value_counts())

    return X, y

def encode_categorical_features(X):
    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore",
    )

    encoded_gender = encoder.fit_transform(X[["gender"]])
    encoded_columns = encoder.get_feature_names_out(["gender"])

    encoded_df = pd.DataFrame(
        encoded_gender,
        columns=encoded_columns,
        index=X.index
    )

    X = X.drop(columns=["gender"])

    X = pd.concat([X, encoded_df], axis=1)

    print("\n========== ONE-HOT ENCODING ==========")
    print("Encoded columns:", encoded_columns.tolist())
    print("Updated feature shape:", X.shape)
    print("\nEncoded data:")
    print(X[["gender_Female", "gender_Male"]].head())

    return X

def scale_features(X_train, X_test):

    scaler = StandardScaler()

    numerical_columns = X_train.select_dtypes(
        include=["number"]
    ).columns.difference(
        ["gender_Female", "gender_Male"]
    ).tolist()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numerical_columns] = scaler.fit_transform(
        X_train[numerical_columns]
    )

    X_test_scaled[numerical_columns] = scaler.transform(
        X_test[numerical_columns]
    )

    print("\n========== FEATURE SCALING ==========")
    print("Scaled training shape:", X_train_scaled.shape)
    print("Scaled testing shape:", X_test_scaled.shape)

    print("\nScaled training data:")
    print(X_train_scaled.head())

    print("\nScaled numerical feature means:")
    print(X_train_scaled[numerical_columns].mean().round(2))

    print("\nScaled numerical feature standard deviations:")
    print(X_train_scaled[numerical_columns].std().round(2))

    print("\nGender columns after scaling:")
    print(X_train_scaled[["gender_Female", "gender_Male"]].head())

    return X_train_scaled, X_test_scaled


def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\n========== TRAIN TEST SPLIT ==========")

    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)

    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    return X_train, X_test, y_train, y_test

