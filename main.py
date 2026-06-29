import pandas as pd

from src.preprocessing import preprocess_data
from src.train import train_models
from src.evaluate import evaluate_models
from src.visualize import (
    save_confusion_matrix,
    save_roc_curve
)
from src.feature_importance import plot_feature_importance


# Data preprocessing
X_train, X_test, y_train, y_test, feature_names = preprocess_data(
    "data/CreditWorthiness.xlsx"
)

# Train models
models = train_models(X_train, y_train)

# Evaluate models
results = evaluate_models(
    models,
    X_test,
    y_test
)

# Save confusion matrices and ROC curves
for model_name, model in models.items():

    save_confusion_matrix(
        model,
        X_test,
        y_test,
        model_name
    )

    save_roc_curve(
        model,
        X_test,
        y_test,
        model_name
    )


# Plot feature importance for Random Forest
rf_model = models["Random Forest"]

plot_feature_importance(
    rf_model,
    feature_names
)


# Create comparison table
comparison_df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print(comparison_df)

comparison_df.to_csv(
    "outputs/model_comparison.csv"
)