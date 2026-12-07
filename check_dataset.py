import csv


def check_dataset():
    with open("data/dataset.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames != ["Message", "Label"]:
            raise ValueError("Invalid dataset headers.")

        total = 0
        phishing = 0
        normal = 0
        empty_rows = 0
        invalid_labels = 0

        unique_messages = set()

        for row in reader:
            total += 1

            message = (row["Message"] or "").strip()
            label = (row["Label"] or "").strip()

            if not message or not label:
                empty_rows += 1
                continue

            unique_messages.add(message)

            if label == "Phishing":
                phishing += 1
            elif label == "Normal":
                normal += 1
            else:
                invalid_labels += 1

        duplicate_count = (
            total - empty_rows - len(unique_messages)
        )

        print("Total rows:", total)
        print("Phishing:", phishing)
        print("Normal:", normal)
        print("Empty rows:", empty_rows)
        print("Invalid labels:", invalid_labels)
        print("Duplicate messages:", duplicate_count)


if __name__ == "__main__":
    check_dataset()
