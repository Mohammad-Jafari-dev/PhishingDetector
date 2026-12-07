from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        labels=["Phishing", "Normal"],
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["Phishing", "Normal"]
    )

    return {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix
    }
