import csv
from sklearn.model_selection import train_test_split


def load_dataset(file_path="data/dataset.csv"):
    messages = []
    labels = []

    with open(file_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != ["Message", "Label"]:
            raise ValueError("Dataset must contain Message and Label columns.")

        for row in reader:
            message = row["Message"].strip()
            label = row["Label"].strip()

            if not message or not label:
                raise ValueError("Message or label cannot be empty.")

            if label not in ["Phishing", "Normal"]:
                raise ValueError("Invalid label: " + label)

            messages.append(message)
            labels.append(label)

    if not messages:
        raise ValueError("Dataset is empty.")

    if len(set(labels)) != 2:
        raise ValueError("Dataset must contain both classes.")

    return messages, labels


def split_dataset(messages, labels):
    return train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
