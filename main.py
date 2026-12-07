
from colorama import init, Fore, Style

from src.dataset import load_dataset, split_dataset
from src.preprocessing import vectorize_texts
from src.model import train_model
from src.evaluation import evaluate_model
from src.predictor import predict_message


def print_banner():
    init()

    font = {
        "P": ["|||||", "|   |", "|||||", "|    ", "|    "],
        "H": ["|   |", "|   |", "|||||", "|   |", "|   |"],
        "I": ["|||||", "  |  ", "  |  ", "  |  ", "|||||"],
        "S": ["|||||", "|    ", "|||||", "    |", "|||||"],
        "N": ["|   |", "||  |", "| | |", "|  ||", "|   |"],
        "G": ["|||||", "|    ", "| |||", "|   |", "|||||"],
        "D": ["|||| ", "|   |", "|   |", "|   |", "|||| "],
        "E": ["|||||", "|    ", "|||| ", "|    ", "|||||"],
        "T": ["|||||", "  |  ", "  |  ", "  |  ", "  |  "],
        "C": ["|||||", "|    ", "|    ", "|    ", "|||||"],
        "O": ["|||||", "|   |", "|   |", "|   |", "|||||"],
        "R": ["|||| ", "|   |", "|||| ", "|  | ", "|   |"],
        " ": ["   ", "   ", "   ", "   ", "   "]
    }

    title = "PHISHING DETECTOR"

    print("\n")

    for row in range(5):
        line = "  ".join(font[char][row] for char in title)
        print(Fore.GREEN + line + Style.RESET_ALL)

    print("\n")


def main():
    print_banner()

    # Load dataset
    messages, labels = load_dataset()

    # Split dataset
    x_train, x_test, y_train, y_test = split_dataset(
        messages,
        labels
    )

    # Process text
    vectorizer, x_train_tfidf, x_test_tfidf = vectorize_texts(
        x_train,
        x_test
    )

    # Train model
    model = train_model(x_train_tfidf, y_train)

    # Evaluate model internally
    evaluate_model(model, x_test_tfidf, y_test)

    print("=" * 50)
    print("MESSAGE PREDICTION")
    print("Type 'exit' to quit.")
    print("=" * 50)

    while True:
        message = input("\nEnter a message: ").strip()

        if message.lower() == "exit":
            print("Program closed.")
            break

        if not message:
            print("Please enter a message.")
            continue

        try:
            result = predict_message(
                message,
                vectorizer,
                model
            )

            print("\nPrediction:", result["prediction"])
            print("Class probabilities:")

            for label, probability in result["probabilities"].items():
                print(
                    label + ":",
                    round(probability * 100, 2),
                    "%"
                )

            print("\nNote: Phishing Detector can make mistakes.")

        except ValueError as error:
            print("Error:", error)


if __name__ == "__main__":
    main()
