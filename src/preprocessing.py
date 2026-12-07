from sklearn.feature_extraction.text import TfidfVectorizer


def clean_text(text):
    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = text.strip()

    if not text:
        raise ValueError("Input text can't be empty")

    text = text.lower()
    text = " ".join(text.split())

    return text


def vectorize_texts(x_train, x_test):
    x_train = [clean_text(text) for text in x_train]
    x_test = [clean_text(text) for text in x_test]

    vectorizer = TfidfVectorizer()

    x_train_tfidf = vectorizer.fit_transform(x_train)
    x_test_tfidf = vectorizer.transform(x_test)

    return vectorizer, x_train_tfidf, x_test_tfidf
