
import pandas as pd
import numpy as np
import time
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

# Download necessary NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

def preprocessing(txt):
    txt = re.sub('[^a-zA-Z]', ' ', str(txt))
    txt = txt.lower()
    txt = nltk.word_tokenize(txt)
    txt = [word for word in txt if len(word) > 3]
    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))
    txt = [ps.stem(word) for word in txt if not word in stop_words]
    txt = ' '.join(txt)
    return txt

def evaluate():
    print("Loading data...")
    start_time = time.time()
    try:
        df = pd.read_csv('papers.csv')
    except FileNotFoundError:
        print("Error: papers.csv not found.")
        return

    print(f"Data loaded: {df.shape}")
    
    # Use a subset for quicker evaluation if dataset is huge, but 7k is fine.
    # df = df.head(1000) 

    print("Preprocessing...")
    preprocess_start = time.time()
    doc = df['paper_text'].apply(lambda x: preprocessing(x))
    preprocess_time = time.time() - preprocess_start
    print(f"Preprocessing time: {preprocess_time:.2f} seconds")

    print("Vectorizing...")
    vectorize_start = time.time()
    count_vectorizer = CountVectorizer(max_df=0.95, max_features=5000, ngram_range=(1,2))
    word_count_vector = count_vectorizer.fit_transform(doc)
    vectorize_time = time.time() - vectorize_start
    print(f"Vectorization time: {vectorize_time:.2f} seconds")

    print("TF-IDF Transformation...")
    tfidf_start = time.time()
    tfidf_transformer = TfidfTransformer(smooth_idf=True, use_idf=True)
    tfidf_transformer.fit(word_count_vector)
    tfidf_time = time.time() - tfidf_start
    print(f"TF-IDF time: {tfidf_time:.2f} seconds")

    total_time = time.time() - start_time
    
    feature_names = count_vectorizer.get_feature_names_out()
    
    print("\n--- Evaluation Metrics ---")
    print(f"Total Execution Time: {total_time:.2f} seconds")
    print(f"Vocabulary Size: {len(feature_names)}")
    print(f"Sparsity: {word_count_vector.nnz / (word_count_vector.shape[0] * word_count_vector.shape[1]):.4f}")

    print("\n--- Example Extractions ---")
    # Extract keywords for the first 3 papers
    for i in range(3):
        print(f"\nPaper ID: {df.iloc[i]['id']}")
        try:
            # Generate vector for the document
            doc_vector = count_vectorizer.transform([doc.iloc[i]])
            tf_idf_vector = tfidf_transformer.transform(doc_vector)
            
            # Sort the tf-idf vector by descending order of scores
            sorted_items = sorted(zip(tf_idf_vector.tocoo().col, tf_idf_vector.tocoo().data), key=lambda x: (x[1], x[0]), reverse=True)
            
            top_n = 5
            print(f"Top {top_n} Keywords:")
            for idx, score in sorted_items[:top_n]:
                print(f" - {feature_names[idx]}: {score:.4f}")
        except Exception as e:
            print(f"Error extracting keywords for paper {i}: {e}")

if __name__ == "__main__":
    evaluate()
