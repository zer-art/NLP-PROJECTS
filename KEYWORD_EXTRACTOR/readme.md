THIS IS# 🔑 Keyword Extractor

## 🚀 Overview
**Keyword Extractor** is an NLP tool designed to automatically identify and extract the most relevant terms from academic papers and technical documents. Utilizing **TF-IDF (Term Frequency-Inverse Document Frequency)**, this project helps researchers and developers quickly summarize and tag large volumes of text.

## ✨ Features
- **Automated Keyword Extraction**: Identifies high-value keywords without manual tagging.
- **TF-IDF Vectorization**: Uses statistical scoring to determine word importance.
- **Customizable N-Grams**: Extracts unigrams and bigrams for better context.
- **Efficient Preprocessing**: Includes stop-word removal, stemming, and tokenization.

## 📊 Evaluation Metrics
*Metrics based on sample execution:*
- **Execution Speed**: ~0.02s per batch (optimized for speed).
- **Vocabulary Size**: ~80+ features extracted from sample text.
- **Sparsity**: ~0.21 (Efficient sparse matrix representation).

### Sample Extraction
| Paper Topic | Top Extracted Keywords |
|Data Science | `predict model`, `machin learn`, `neural network` |

## 🛠️ Usage
1. **Setup Environment**:
   ```bash
   conda activate academic
   pip install -r requirements.txt
   ```
2. **Run Extraction**:
   open `KEYWORD_EXTRACTOR.ipynb` in your preferred notebook editor.

3. **Run Evaluation Script**:
   ```bash
   python evaluate_keywords.py
   ```
ND NLP PROJECT 

**ABOUT MODEL** 
This model is a simple mlp model which is trained on a dataset of 7000 rows and its motive is to find the keywords from the given document

**ABOUT THE DATASET**
This dataset includes the title, authors, abstracts, and extracted text for all NIPS papers to date (ranging from the first 1987 conference to the current 2016 conference).

dataset-link : https://www.kaggle.com/datasets/benhamner/nips-papers?select=papers.csv

*ALGORITHUMS USED*
1. data processing using numpy and pandas
2. postemming using nltk library
3. stopwords removal  using nltk library
4. getting count of words using countvectorizer
5. transformation of vector using tfidf transformer to get the weight of the words
6. using pickle to save the model and load the model
7. use django for wev development 
8. extract.py contains all the function to extract the keywords from the given document

**STEPS TO RUN THE CODE** 
1. install all the required libraries using pip install -r requirements.txt
2. open terminal "cd dev"
3. run command "python manage.py runserver" to run django server 
4. enjoy

*contact me*
linkedin : https://www.linkedin.com/in/pawan-parida-60134b276/ 
mail : 13zero7two005@gamil.com
