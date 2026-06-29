import pandas as pd
import matplotlib.pyplot as plt


def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    df = df.sort_values(by="Importance", ascending=False)

    print(df.head(10))

    plt.figure(figsize=(10, 6))
    plt.barh(df["Feature"], df["Importance"])
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance Score")
    plt.gca().invert_yaxis()

    plt.savefig("outputs/feature_importance.png")
    plt.show()