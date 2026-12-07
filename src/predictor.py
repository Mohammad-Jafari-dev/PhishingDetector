from src.preprocessing import clean_text


def predict_message(message, vectorizer, model):
    cleaned_message = clean_text(message)

    message_tfidf = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_tfidf)[0]

    probabilities = model.predict_proba(message_tfidf)[0]

    probability_by_class = dict(zip(model.classes_, probabilities))

    return {
        "prediction": prediction,
        "probabilities": probability_by_class
    }
