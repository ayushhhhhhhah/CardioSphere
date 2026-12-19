import pandas as pd

def perform_eda(df):
    print("\n========== CARDIOSPHERE EDA ==========")

    # 1. Dataset dimensions
    print("\nDataset Shape:")
    print(df.shape)

    # 2. Statistical summary
    print("\nStatistical Summary:")
    print(df.describe())

    # 3. Risk category distribution
    print("\nRisk Category Distribution:")
    print(df["risk_category"].value_counts())

    # 4. Risk category percentages
    print("\nRisk Category Percentage:")
    print(df["risk_category"].value_counts(normalize=True) * 100)

    # 5. Categorical feature distribution
    print("\nGender Distribution:")
    print(df["gender"].value_counts())

    print("\nEDA completed successfully!")

    # 6. Missing value analysis
    print("\n========== MISSING VALUE ANALYSIS ==========")
    print(df.isnull().sum())
    print("\nTotal missing values:", df.isnull().sum().sum())

    # 7. Duplicate analysis
    print("\n========== DUPLICATE ANALYSIS ==========")
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate patient IDs:", df["patient_id"].duplicated().sum())

    # 8. Data types
    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    # 9. Unique values in categorical columns
    print("\n========== CATEGORICAL ANALYSIS ==========")
    print("Gender:", df["gender"].unique())
    print("Risk categories:", df["risk_category"].unique())

    # 10. Numerical feature ranges
    print("\n========== FEATURE RANGES ==========")
    numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

    for column in numerical_columns:
        print(f"\n{column}")
        print("Minimum:", df[column].min())
        print("Maximum:", df[column].max())

    print("\nData quality analysis completed!")

    print("\n========== CORRELATION ANALYSIS ==========")

    numerical_df = df.select_dtypes(include=["int64", "float64"])
    correlation = numerical_df.corr()

    print(correlation.round(2))

    # 12. Feature analysis based on risk category

    print("\n========== FEATURE ANALYSIS BY RISK CATEGORY ==========")
    risk_analysis = df.groupby("risk_category").mean(numeric_only=True)
    print(risk_analysis.round(2))

    # 12. Feature analysis based on risk category

    print("\n========== FEATURE ANALYSIS BY RISK CATEGORY ==========")

    features = df.select_dtypes(include=["int64", "float64"]).drop(
        columns=["patient_id"]
    ).columns

    for feature in features:
        print(f"\nFeature: {feature}")

        analysis = df.groupby("risk_category")[feature].agg(
            ["mean", "std", "min", "max"]
        )

        print(analysis.round(2))

        # 13. Heart rate distribution by risk category

        print("\n========== HEART RATE DISTRIBUTION ==========")

        df["heart_rate_range"] = pd.cut(
            df["heart_rate"],
            bins=[59, 70, 80, 90, 100],
            labels=["60-70", "71-80", "81-90", "91-99"]
        )

        heart_rate_analysis = pd.crosstab(
            df["heart_rate_range"],
            df["risk_category"]
        )

        print(heart_rate_analysis)

        # 14. Heart rate distribution in percentages

        print("\n========== HEART RATE RISK PERCENTAGES ==========")

        heart_rate_percentage = pd.crosstab(
            df["heart_rate_range"],
            df["risk_category"],
            normalize="index"
        ) * 100

        print(heart_rate_percentage.round(2))

        # 15. Check risk categories for heart rates above 90

        print("\n========== HEART RATE THRESHOLD CHECK ==========")

        high_hr = df[df["heart_rate"] > 90]

        print("Records with heart rate above 90:", len(high_hr))

        print("\nRisk category distribution:")
        print(high_hr["risk_category"].value_counts())

        print("\nPercentage distribution:")
        print(
            high_hr["risk_category"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )
        # 16. Gender vs Risk Category

        print("\n========== GENDER VS RISK CATEGORY ==========")

        gender_analysis = pd.crosstab(
            df["gender"],
            df["risk_category"]
        )

        print(gender_analysis)

        gender_percentage = pd.crosstab(
            df["gender"],
            df["risk_category"],
            normalize="index"
        ) * 100

        print("\nGender-wise Risk Percentages:")
        print(gender_percentage.round(2))

        # 17. Outlier Detection using IQR

        print("\n========== OUTLIER DETECTION ==========")

        numerical_df = df.select_dtypes(
            include=["int64", "float64"]
        ).drop(columns=["patient_id"])

        for feature in numerical_df.columns:
            Q1 = numerical_df[feature].quantile(0.25)
            Q3 = numerical_df[feature].quantile(0.75)

            IQR = Q3 - Q1

            lower_bound = Q1 - (1.5 * IQR)
            upper_bound = Q3 + (1.5 * IQR)

            outliers = numerical_df[
                (numerical_df[feature] < lower_bound) |
                (numerical_df[feature] > upper_bound)
                ]

            print(f"\nFeature: {feature}")
            print("Lower Bound:", round(lower_bound, 2))
            print("Upper Bound:", round(upper_bound, 2))
            print("Outlier Count:", len(outliers))

            # 18. Inspect BMI Outliers

            print("\n========== BMI OUTLIER INSPECTION ==========")

            Q1 = df["bmi"].quantile(0.25)
            Q3 = df["bmi"].quantile(0.75)

            IQR = Q3 - Q1

            upper_bound = Q3 + (1.5 * IQR)

            bmi_outliers = df[df["bmi"] > upper_bound]

            print("Total BMI outliers:", len(bmi_outliers))

            print("\nBMI Outlier Statistics:")
            print(bmi_outliers["bmi"].describe())

            print("\nRisk Category Distribution:")
            print(bmi_outliers["risk_category"].value_counts())

            print("\nSample BMI Outlier Records:")
            print(
                bmi_outliers[
                    ["age", "weight_kg", "height_m", "bmi", "risk_category"]
                ].head(10)
            )

            # 19. Derived Feature Validation

            print("\n========== DERIVED FEATURE VALIDATION ==========")

            # Calculate expected values
            calculated_bmi = df["weight_kg"] / (df["height_m"] ** 2)

            calculated_pulse_pressure = (
                    df["systolic_bp"] - df["diastolic_bp"]
            )

            calculated_map = (
                                     df["systolic_bp"] + (2 * df["diastolic_bp"])
                             ) / 3

            # Calculate differences
            print("\nBMI Difference:")
            print((df["bmi"] - calculated_bmi).abs().describe())

            print("\nPulse Pressure Difference:")
            print((df["pulse_pressure"] - calculated_pulse_pressure).abs().describe())

            print("\nMAP Difference:")
            print((df["map"] - calculated_map).abs().describe())