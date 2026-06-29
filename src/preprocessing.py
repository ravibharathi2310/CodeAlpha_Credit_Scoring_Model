import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def preprocess_data(filepath):

    # Load dataset
    df = pd.read_excel(filepath)

    # -----------------------------
    # Convert target variable
    # good -> 1
    # bad -> 0
    # -----------------------------
    df["creditScore"] = df["creditScore"].map({
        "good": 1,
        "bad": 0
    })

    # -----------------------------
    # Encode categorical features
    # -----------------------------
    categorical_cols = df.select_dtypes(include="object").columns

    encoders = {}

    for col in categorical_cols:
        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(df[col])

        encoders[col] = encoder

    # Save encoders
    joblib.dump(encoders, "models/encoders.pkl")

    # -----------------------------
    # Separate features and target
    # -----------------------------
    X = df.drop("creditScore", axis=1)
    y = df["creditScore"]

    # Save feature names
    feature_names = X.columns.tolist()

    # -----------------------------
    # Train-Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -----------------------------
    # Feature Scaling
    # -----------------------------
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save scaler
    joblib.dump(scaler, "models/scaler.pkl")

    return X_train, X_test, y_train, y_test, feature_names