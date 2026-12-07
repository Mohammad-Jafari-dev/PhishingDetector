# 🛡️ PhishingDetector

<p align="center">
  <img src="assets/images/project_overview.png" alt="PhishingDetector Project Overview" width="100%">
</p>

<h3 align="center">An ML-powered tool for detecting phishing messages.</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange?logo=scikitlearn&logoColor=white" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Status-v1.0-00C853" alt="Version 1.0">
  <img src="https://img.shields.io/badge/License-Custom-lightgrey" alt="License">
</p>

---

## Overview

**PhishingDetector** is a command-line machine learning project designed to classify text messages into two categories:

- **Phishing** — Messages identified as potentially deceptive.
- **Normal** — Messages classified as normal.

The project uses TF-IDF for text feature extraction and Multinomial Naive Bayes for classification.

It was built as a practical machine learning project to explore text preprocessing, feature extraction, model training, and evaluation.

## Features

- Text preprocessing and normalization
- TF-IDF feature extraction
- Multinomial Naive Bayes classification
- Dataset validation
- Model evaluation and performance reporting
- Interactive command-line predictions
- Prediction scores for each class
- Unit tests using Pytest

## How It Works

<p align="center">
  <img src="assets/images/project-architecture.png" alt="PhishingDetector Architecture" width="100%">
</p>

The project follows this workflow:

1. **Dataset Loading** — Reads messages and their corresponding labels.
2. **Data Validation** — Checks dataset structure, empty values, and invalid labels.
3. **Text Preprocessing** — Normalizes and cleans input messages.
4. **Feature Extraction** — Converts text into numerical features using TF-IDF.
5. **Model Training** — Trains a Multinomial Naive Bayes classifier.
6. **Evaluation** — Measures performance using classification metrics.
7. **Prediction** — Classifies new messages through an interactive CLI.

## Dataset

The project uses a dataset containing **850 messages**.

| Category | Number of Messages |
|---|---:|
| Phishing | 400 |
| Normal | 450 |
| **Total** | **850** |

The dataset is stored in `data/dataset.csv` and uses two columns:

- `Message`
- `Label`

The dataset was divided using a stratified 80/20 split:

- Training set: 680 messages
- Testing set: 170 messages

## Model Performance

The model was evaluated on the held-out test set.

<p align="center">
  <img src="assets/images/live_demo.png" alt="PhishingDetector Live Demo" width="100%">
</p>

| Metric | Score |
|---|---:|
| Accuracy | **96.47%** |
| Phishing Precision | 0.95 |
| Phishing Recall | 0.97 |
| Phishing F1-score | 0.96 |
| Normal Precision | 0.98 |
| Normal Recall | 0.96 |
| Normal F1-score | 0.97 |

### Confusion Matrix

| Actual / Predicted | Phishing | Normal |
|---|---:|---:|
| Phishing | 78 | 2 |
| Normal | 4 | 86 |

**Note:** These results represent performance on one stratified test split. They do not guarantee real-world detection accuracy. The model may produce incorrect predictions.

## Technologies

- Python 3.8
- NumPy
- SciPy
- Scikit-learn
- Pytest
- Colorama

## Project Structure

```text
PhishingDetector/
│
├── assets/
│   └── images/
│       ├── project_overview.png
│       ├── live_demo.png
│       └── project-architecture.png
│
├── data/
│   └── dataset.csv
│
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│   └── predictor.py
│
├── tests/
│   ├── __init__.py
│   ├── test_dataset.py
│   ├── test_preprocessing.py
│   └── test_model.py
│
├── check_dataset.py
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Mohammad-Jafari-dev/PhishingDetector.git
cd PhishingDetector
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
python main.py
```

## Run Tests

To execute the test suite:

```bash
python -m pytest -v
```

## Dataset Validation

To validate the dataset independently:

```bash
python check_dataset.py
```

## Disclaimer

PhishingDetector is an educational machine learning project.

It is intended for experimentation and learning purposes. It should not be considered a complete security solution or used as the sole method for identifying phishing attempts.

Always verify suspicious messages through trusted channels.

## License

This project is distributed under the custom license included in the `LICENSE` file.

Please review the license before using, modifying, or redistributing this project.

## Author

**Mohammad Jafari**

Aspiring AI Engineer | Machine Learning | AI Development

<p align="center">
  <a href="https://github.com/Mohammad-Jafari-dev">GitHub</a> •
  <a href="https://x.com/MohammadJafdev">X</a> •
  <a href="https://t.me/Mohammad_Jafari_dev">Telegram</a> •
  <a href="https://t.me/DeveloperError1">Telegram Channel</a>
</p>

<p align="center">
  <b>Learn. Build. Evolve.</b>
</p>