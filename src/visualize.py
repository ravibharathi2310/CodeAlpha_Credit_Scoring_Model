import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


def save_confusion_matrix(model, X_test, y_test, model_name):

    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.title(f"{model_name} Confusion Matrix")

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(f"outputs/{filename}_cm.png")
    plt.close()


def save_roc_curve(model, X_test, y_test, model_name):

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test
    )

    plt.title(f"{model_name} ROC Curve")

    filename = model_name.lower().replace(" ", "_")

    plt.savefig(f"outputs/{filename}_roc.png")
    plt.close()