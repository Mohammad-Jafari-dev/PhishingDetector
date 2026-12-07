import pytest
from src.preprocessing import clean_text, vectorize_texts


def test_lowercase():
    result = clean_text("HELLO WORLD")

    assert result == "hello world"


def test_strip_whitespace():
    result = clean_text("  Hello World  ")

    assert result == "hello world"


def test_non_string_input():
    with pytest.raises(TypeError):
        clean_text(123)


def test_empty_text():
    with pytest.raises(ValueError):
        clean_text("")


def test_whitespace_only():
    with pytest.raises(ValueError):
        clean_text("   ")


def test_normalize_whitespace():
    result = clean_text("  Hello    World   ")

    assert result == "hello world"


def test_preserve_urls():
    result = clean_text("Visit https://example.com NOW")

    assert result == "visit https://example.com now"


def test_preserve_numbers():
    result = clean_text("Your code is 123456")

    assert result == "your code is 123456"


def test_preserve_punctuation():
    result = clean_text("URGENT! Your account costs $100.")

    assert result == "urgent! your account costs $100."


def test_vectorize_texts():
    x_train = [
        "secure account",
        "normal meeting",
        "account security"
    ]

    x_test = [
        "secure meeting"
    ]

    vectorizer, x_train_tfidf, x_test_tfidf = vectorize_texts(
        x_train,
        x_test
    )

    # Check the number of samples and features.
    assert x_train_tfidf.shape[0] == 3
    assert x_test_tfidf.shape[0] == 1
    assert x_train_tfidf.shape[1] == len(
        vectorizer.get_feature_names_out()
    )

    # Train and test data must use the same feature space.
    assert x_train_tfidf.shape[1] == x_test_tfidf.shape[1]


def test_vectorizer_does_not_learn_from_test():
    x_train = [
        "secure account",
        "normal meeting"
    ]

    x_test = [
        "unknown vocabulary"
    ]

    vectorizer, x_train_tfidf, x_test_tfidf = vectorize_texts(
        x_train,
        x_test
    )

    # Words that only appear in test data must not enter the vocabulary.
    features = list(vectorizer.get_feature_names_out())

    assert "unknown" not in features
    assert "vocabulary" not in features
