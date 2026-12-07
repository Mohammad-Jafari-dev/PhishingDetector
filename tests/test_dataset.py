import pytest
from src.dataset import load_dataset, split_dataset


def test_load_dataset():
    messages, labels = load_dataset()

    assert len(messages) == 850
    assert len(labels) == 850


def test_label_counts():
    messages, labels = load_dataset()

    assert labels.count("Phishing") == 400
    assert labels.count("Normal") == 450


def test_dataset_lengths_match():
    messages, labels = load_dataset()

    assert len(messages) == len(labels)


def test_empty_message():
    with open("tests/invalid_dataset.csv", "w", encoding="utf-8") as file:
        file.write("Message,Label\n,Normal\n")

    with pytest.raises(ValueError):
        load_dataset("tests/invalid_dataset.csv")


def test_empty_label():
    with open("tests/invalid_dataset.csv", "w", encoding="utf-8") as file:
        file.write("Message,Label\nHello,\n")

    with pytest.raises(ValueError):
        load_dataset("tests/invalid_dataset.csv")


def test_invalid_label():
    with open("tests/invalid_dataset.csv", "w", encoding="utf-8") as file:
        file.write("Message,Label\nHello,Unknown\n")

    with pytest.raises(ValueError):
        load_dataset("tests/invalid_dataset.csv")


def test_empty_dataset():
    with open("tests/invalid_dataset.csv", "w", encoding="utf-8") as file:
        file.write("Message,Label\n")

    with pytest.raises(ValueError):
        load_dataset("tests/invalid_dataset.csv")


def test_invalid_headers():
    with open("tests/invalid_dataset.csv", "w", encoding="utf-8") as file:
        file.write("Text,Category\nHello,Normal\n")

    with pytest.raises(ValueError):
        load_dataset("tests/invalid_dataset.csv")


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_dataset("tests/nonexistent.csv")


def test_split_dataset():
    messages, labels = load_dataset()

    x_train, x_test, y_train, y_test = split_dataset(
        messages,
        labels
    )

    assert len(x_train) == 680
    assert len(x_test) == 170
    assert len(y_train) == 680
    assert len(y_test) == 170

    assert y_train.count("Phishing") == 320
    assert y_train.count("Normal") == 360

    assert y_test.count("Phishing") == 80
    assert y_test.count("Normal") == 90
