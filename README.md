# Product Review Sentiment Analysis Using Machine Learning

## Project Overview

This project is a Machine Learning application that
classifies customer product reviews as Positive or Negative.

The application uses Natural Language Processing (NLP)
techniques and a Logistic Regression classification model.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Visual Studio Code

## Dataset

The project uses the Amazon Product Reviews dataset
from the UCI Sentiment Labelled Sentences collection.

Dataset contains:
- 1000 product reviews
- 500 positive reviews
- 500 negative reviews

## Project Workflow

1. Import product review dataset.
2. Clean review text.
3. Convert text into numerical features using TF-IDF.
4. Split data into training and testing sets.
5. Train Logistic Regression classifier.
6. Evaluate using Accuracy and F1-score.
7. Predict sentiment for new customer reviews.

## Machine Learning Model

Algorithm: Logistic Regression

Training Data: 80%

Testing Data: 20%

## Model Evaluation

The model is evaluated using:

- Accuracy Score
- F1-score
- Classification Report

## Features

- Positive and Negative sentiment classification
- Text preprocessing
- TF-IDF feature extraction
- Machine Learning prediction
- Interactive user review input

## How to Run

Install required libraries:

pip install pandas numpy scikit-learn

Run the application:

python main.py

## Conclusion

This project demonstrates how Machine Learning
and Natural Language Processing can be used
to analyze customer feedback and automatically
classify product reviews.