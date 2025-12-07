
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, classification_report
import time

# Download nltk data if not present
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def clean_text(text):
    text = re.sub(r'http[s]?://\S+|www\.\S+', '', str(text))
    text = re.sub(r'[^\w\s]', '', text, re.UNICODE)
    text = text.lower()
    stop_words = set(stopwords.words('english'))
    text = [word for word in text.split() if word not in stop_words]
    text = ' '.join(text)
    return text

def evaluate():
    print("Loading data...")
    try:
        df = pd.read_csv('UpdatedResumeDataSet.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Data shape: {df.shape}")
    print("Cleaning text...")
    start_time = time.time()
    df['Cleaned_Resume'] = df['Resume'].apply(clean_text)
    print(f"Cleaning finished in {time.time() - start_time:.2f}s")

    print("Encoding labels...")
    le = LabelEncoder()
    df['Category_ID'] = le.fit_transform(df['Category'])
    
    # Save mapping for later
    category_mapping = dict(zip(le.transform(le.classes_), le.classes_))

    print("Vectorizing...")
    tfidf = TfidfVectorizer(stop_words='english')
    word_matrix = tfidf.fit_transform(df['Cleaned_Resume'])
    print(f"Feature matrix shape: {word_matrix.shape}")

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(word_matrix, df['Category_ID'], test_size=0.2, random_state=42)

    print("Training Model (OneVsRest + KNN)...")
    model_start = time.time()
    knn = OneVsRestClassifier(KNeighborsClassifier())
    knn.fit(X_train, y_train)
    print(f"Training finished in {time.time() - model_start:.2f}s")

    print("Evaluating...")
    knn_pred = knn.predict(X_test)
    acc = accuracy_score(y_test, knn_pred)
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    # Get unique labels in y_test to avoid warnings if some classes are missing in test set
    unique_labels = sorted(list(set(y_test)))
    target_names = [category_mapping[label] for label in unique_labels]
    
    print(classification_report(y_test, knn_pred, labels=unique_labels, target_names=target_names))

if __name__ == "__main__":
    evaluate()
