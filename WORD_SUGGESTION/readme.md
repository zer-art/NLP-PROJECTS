# ✍️ Word Suggestion & Autocorrect

## 🚀 Overview
**Word Suggestion** is a probabilistic autocorrect system designed to suggest the most likely correct words for misspelled inputs. Trained on the classic **Moby Dick** corpus, it combines **Levenshtein Distance** for candidate generation with **Word Probability** ranking to deliver intelligent suggestions.

## ✨ Features
- **Probabilistic Model**: Ranks suggestions based on their frequency in the training corpus (Moby Dick).
- **Edit Distance Algorithm**: Uses Levenshtein distance to find words similar to the input.
- **Top-N Suggestions**: Returns the top 5 most likely candidates for any given word.
- **Lightweight**: Pure Python implementation using `textdistance` and `pandas`.

## 📊 Evaluation Metrics
*Evaluated on a set of common typos against the Moby Dick vocabulary:*
- **Top-3 Accuracy**: **60.00%**
- **Average Latency**: **~350 ms** (on local CPU)
- **Top-1 Accuracy**: **30.00%**
*Note: Accuracy is heavily dependent on the training corpus (19th-century English).*

## 🛠️ Usage
1. **Setup Environment**:
   ```bash
   conda activate academic
   pip install textdistance pandas
   ```

2. **Run Autocorrect**:
   ```bash
   cd dev/app
   python -c "import suggest; print(suggest.autocorrect('whales'))"
   ```

3. **Run Evaluation**:
   ```bash
   cd dev/app
   python evaluate_suggestion.py
   ```

## 📂 Project Structure
- `autocorrect book.txt`: Training text corpus (*Moby Dick*).
- `dev/app/suggest.py`: Main logic for vocabulary building and suggestion.
- `dev/app/evaluate_suggestion.py`: Script to benchmark accuracy and latency.
