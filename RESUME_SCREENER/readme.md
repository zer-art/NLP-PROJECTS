THIS# 📄 Resume Screener

## 🚀 Overview
**Resume Screener** is an intelligent NLP application designed to automate the categorization of resumes into job domains. By leveraging **TF-IDF vectorization** and a **K-Nearest Neighbors (KNN)** classifier wrapped in a **OneVsRest** strategy, it accurately predicts candidate suitability for various roles.

## ✨ Features
- **Multi-Class Classification**: Categorizes resumes into 25+ distinct job roles (e.g., Data Science, Java Developer, DevOps).
- **Text Preprocessing**: specialized cleaning pipeline for resume text (URL removal, special character handling).
- **High Accuracy**: Optimized model configuration yielding 98% classification accuracy.

## 📊 Evaluation Metrics
> [!NOTE]
> **Transparency Note**: The high accuracy reported here is observed on a specific, small dataset of 962 resumes with a static 80/20 train/test split. It is **not** a result of cross-validation on a large-scale diverse dataset.

*Reflecting results from `evaluate_screener.py` run on local environment:*

| Metric | Value | Details |
| :--- | :--- | :--- |
| **Overall Accuracy** | **98.45%** | Measured on 20% test set (193 samples) |
| **Dataset Size** | 962 | Total unique resumes |
| **Train/Test Split** | 80/20 | Random state: 42 |
| **Macro Avg F1** | 0.98 | Balanced performance across classes |

### Category Performance
Perfect precision/recall (1.00) was achieved in the following categories (samples in test set):
- **Java Developer** (15)
- **DevOps Engineer** (14)
- **Operations Manager** (12)
- **Python Developer** (10)

*Note: The high precision is expected given the distinct keyword overlap in this specific dataset.*

## 🛠️ Usage
1. **Setup Environment**:
   ```bash
   conda activate academic
   pip install -r requirements.txt
   ```
2. **Train & Evaluate**:
   ```bash
   python evaluate_screener.py
   ```
   *This script cleans data, trains the model, and outputs detailed classification metrics.*

3. **Inference**:
   See `SCREENER.ipynb` for model saving and loading examples.
Y FIRST NLP PROJECT 

**ABOUT MODEL** 
This model is a simple mlp model which categories the resume on the basis of the data available in the resume 

*ALGORITHUMS USED*
1. data processing using numpy and pandas
2. visualisation of data for better understanding using matplotlib
3. stopwords removal 
4. encoding labels using labelencoder
5. vectorisation of text using tfidf
6. OneVsRestClassifier is used to train multiple classes
7. knn is used for model training

**STEPS TO RUN THE CODE** 
1. install all the required libraries using pip install -r requirements.txt
2. open terminal "cd dev"
3. run command "python manage.py runserver" to run django server 
4. enjoy

*contact me*
linkedin : https://www.linkedin.com/in/pawan-parida-60134b276/ 
mail : 13zero7two005@gamil.com
