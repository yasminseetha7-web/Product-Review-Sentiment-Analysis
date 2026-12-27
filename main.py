import pandas as pd
import numpy as np

# Load Amazon product reviews
df = pd.read_csv(
    "data/amazon_cells_labelled.txt",
    sep="\t",
    header=None,
    names=["Review", "Sentiment"]
)

# Display first 5 reviews
print("\nFirst 5 Product Reviews:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Count positive and negative reviews
print("\nSentiment Distribution:")
print(df["Sentiment"].value_counts())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
import re

# Function to clean review text
def clean_text(text):

    # Convert to lowercase
    text = str(text).lower()

    # Remove special characters
    text = re.sub(r"[^a-z0-9\s']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Apply text cleaning
df["Cleaned_Review"] = df["Review"].apply(clean_text)

# Display cleaned reviews
print("\nOriginal and Cleaned Reviews:")

print(
    df[["Review", "Cleaned_Review"]].head()
)

# Display dataset shape
print("\nUpdated Dataset Shape:")
print(df.shape)
from sklearn.model_selection import train_test_split

# Input features
X = df["Cleaned_Review"]

# Target labels
y = df["Sentiment"].astype(int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", len(X_train))
print("Testing Data:", len(X_test))
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# Convert training reviews into numerical features
X_train_tfidf = vectorizer.fit_transform(X_train)

# Convert testing reviews using same vectorizer
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF Vectorization Completed!")

print("Training Features Shape:", X_train_tfidf.shape)
print("Testing Features Shape:", X_test_tfidf.shape)
from sklearn.linear_model import LogisticRegression

# Create Machine Learning model
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train the model
model.fit(X_train_tfidf, y_train)

print("\nMachine Learning Model Trained Successfully!")

# Predict sentiment on testing data
y_pred = model.predict(X_test_tfidf)

print("\nFirst 10 Predictions:")
print(y_pred[:10])
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Calculate F1-score
f1 = f1_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("F1-Score:", round(f1, 4))

# Detailed classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)
# Step 21: Predict sentiment for new reviews

print("\nPRODUCT REVIEW SENTIMENT PREDICTION")
print("Type 'exit' to stop the application.")

while True:

    review = input("\nEnter your product review: ").strip()

    if review.lower() == "exit":
        print("Thank you for using Sentiment Analysis!")
        break

    if not review:
        print("Please enter a review.")
        continue

    # Clean the new review
    cleaned_review = clean_text(review)

    # Convert review into TF-IDF features
    review_tfidf = vectorizer.transform([cleaned_review])

    # Predict sentiment
    prediction = model.predict(review_tfidf)[0]

    if prediction == 1:
        print("Predicted Sentiment: POSITIVE")
    else:
        print("Predicted Sentiment: NEGATIVE")
