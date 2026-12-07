from src.model import train_model
from src.preprocessing import vectorize_texts
from src.predictor import predict_message


def test_train_model():
    x_train = [
        [0.9, 0.1],
        [0.8, 0.2],
        [0.1, 0.9],
        [0.2, 0.8]
    ]

    y_train = [
        "Phishing",
        "Phishing",
        "Normal",
        "Normal"
    ]

    model = train_model(x_train, y_train)

    assert list(model.classes_) == ["Normal", "Phishing"]
    assert model.n_features_in_ == 2

    predictions = model.predict([
        [0.85, 0.15],
        [0.15, 0.85]
    ])

    assert list(predictions) == ["Phishing", "Normal"]


def test_predict_message():
    x_train = [
        "secure account verification",
        "account security alert",
        "normal team meeting",
        "project meeting schedule"
    ]

    y_train = [
        "Phishing",
        "Phishing",
        "Normal",
        "Normal"
    ]

    vectorizer, x_train_tfidf, x_test_tfidf = vectorize_texts(
        x_train,
        ["secure account"]
    )

    model = train_model(x_train_tfidf, y_train)

    result = predict_message(
        "secure account",
        vectorizer,
        model
    )

    assert result["prediction"] in ["Phishing", "Normal"]
    assert "Phishing" in result["probabilities"]
    assert "Normal" in result["probabilities"]

    # Both class probabilities should add up to approximately one.
    total_probability = sum(result["probabilities"].values())

    assert abs(total_probability - 1.0) < 0.000001


def test_predict_empty_message():
    x_train = [
        "secure account",
        "normal meeting"
    ]

    y_train = [
        "Phishing",
        "Normal"
    ]

    vectorizer, x_train_tfidf, x_test_tfidf = vectorize_texts(
        x_train,
        ["secure account"]
    )

    model = train_model(x_train_tfidf, y_train)

    import pytest

    with pytest.raises(ValueError):
        predict_message("   ", vectorizer, model)
