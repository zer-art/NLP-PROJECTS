# 📧 Spam Detection using BERT

## 🚀 Overview
**Spam Detection using BERT** is a state-of-the-art NLP application that leverages Google's **BERT (Bidirectional Encoder Representations from Transformers)** model to accurately classify emails and SMS messages as "Spam" or "Not Spam" (Ham). The project mimics real-world text classification challenges, handling informal language, slang, and special characters effectively.

## ✨ Features
- **Advanced NLP**: Uses a pre-trained BERT model from TensorFlow Hub for deep semantic understanding.
- **Real-Time Inference**: Streamlit-based web interface for instant feedback.
- **Robustness**: Handles long sequences and complex sentence structures better than traditional ML models.
- **High Performance**: Achieving **~98% Accuracy** on the evaluation dataset.

## 📊 Evaluation Metrics
*Performance largely driven by semantic analysis capabilities:*
- **Accuracy**: **97.7%**
- **Precision (Spam)**: **100%** (Zero False Positives)
- **F1-Score (Macro)**: **0.95**
- **Confusion Matrix**:
  ```
  [[966   0]  <-- Ham correctly classified
   [ 26 123]] <-- Spam correctly classified
  ```

## 🛠️ Usage
1. **Setup Environment**:
   ```bash
   conda activate academic
   pip install tensorflow tensorflow-hub tensorflow-text streamlit
   ```

2. **Run Application**:
   ```bash
   streamlit run app.py
   ```
   *Open the provided URL in your browser to interact with the spam detector.*

3. **Train/Evaluate**:
   ```bash
   python evaluate_spam.py
   ```
   *Automatically handles dependency checks and evaluates performance.*

## 📂 Project Structure
- `app.py`: Streamlit application entry point.
- `model/`: Contains dataset (`spam.csv`) and saved model artifacts (`spam_detector.h5`).
- `evaluate_spam.py`: Script to generate performance metrics.
