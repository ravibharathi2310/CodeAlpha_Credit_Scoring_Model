import joblib
import pandas as pd


def predict_customer(customer):

    # Load saved artifacts
    model = joblib.load("models/random_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
    encoders = joblib.load("models/encoders.pkl")

    # Convert to DataFrame
    df = pd.DataFrame([customer])

    # Encode categorical columns
    for col in df.select_dtypes(include="object").columns:
        df[col] = encoders[col].transform(df[col])

    # Scale features
    df_scaled = scaler.transform(df)

    # Prediction
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]

    if prediction == 1:
        label = "GOOD (Creditworthy)"
    else:
        label = "BAD (Not Creditworthy)"

    return label, probability