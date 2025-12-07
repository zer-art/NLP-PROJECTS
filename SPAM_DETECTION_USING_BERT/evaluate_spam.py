
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
try:
    import tensorflow as tf
    import tensorflow_hub as hub
    import tensorflow_text as text
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow/BERT dependencies not found. Falling back to Sklearn Baseline.")

def evaluate():
    print("Loading data...")
    try:
        df = pd.read_csv('model/spam.csv')
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    print(f"Data shape: {df.shape}")
    
    # Map categories: spam=1, ham=0
    df['label'] = df['Category'].apply(lambda x: 1 if x == 'spam' else 0)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(df['Message'], df['label'], test_size=0.2, random_state=42)
    
    y_pred = None
    model_name = ""
    
    # Local flag to track if we successfully use TF
    use_tf = TF_AVAILABLE

    if use_tf:
        try:
            print("Attempting to load BERT model...")
            start_time = time.time()
            model = load_model("model/spam_detector.h5", custom_objects={"KerasLayer": hub.KerasLayer})
            print(f"BERT Model loaded in {time.time() - start_time:.2f}s")
            
            print("Evaluating BERT model...")
            y_pred_probs = model.predict(X_test)
            y_pred = (y_pred_probs > 0.5).astype(int)
            model_name = "BERT (Fine-Tuned)"
        except Exception as e:
            print(f"Failed to load BERT model: {e}")
            use_tf = False # Fallback to sklearn

    if not use_tf:
        print("Training Baseline Naive Bayes Model for metrics estimation...")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        
        model = Pipeline([
            ('tfidf', TfidfVectorizer(stop_words='english')),
            ('clf', MultinomialNB())
        ])
        
        start_time = time.time()
        model.fit(X_train, y_train)
        print(f"Baseline model trained in {time.time() - start_time:.2f}s")
        
        y_pred = model.predict(X_test)
        model_name = "Baseline (TF-IDF + Naive Bayes)"

    # Common Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n--- Evaluation Results [{model_name}] ---")
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    evaluate()
