# Hotel Reviews Sentiment Analysis (LSTM)

A binary sentiment classification project built with TensorFlow/Keras and NLTK to classify hotel reviews as **positive** or **negative** using an LSTM neural network. The project covers end-to-end data acquisition, class balancing, POS-aware lemmatization, model training and internal evaluation, as well as cross-dataset generalization testing on over 866,000 unseen European hotel reviews.

---

## Project Structure

```text
.
├── .gitignore
├── download_dataset.py                 # Downloads & converts Hugging Face dataset to CSV
├── main.py                             # Training, evaluation, plotting, and artifact saving
├── c1_lstm_model_acc_0.951.keras       # Saved Keras LSTM model (95.05% test accuracy)
├── c1_tokenizer.pkl                    # Saved Keras Word Tokenizer fitted on training data
├── hotel_reviews.csv                   # Exported training dataset (ignored by Git)
├── my_dataset/                         # Hugging Face Arrow dataset cache (ignored by Git)
├── Output/
│   ├── output.txt                      # Full console log of training & internal test run
│   ├── Confusion matrix.png            # Internal test confusion matrix
│   ├── ROC curve.png                   # Internal test ROC curve
│   └── Train-validation-accuracy-loss.png
└── test with another dataset Last/     # Cross-dataset generalization evaluation
    ├── download_dataset.py             # Downloads 515k European hotel reviews dataset
    ├── main.py                         # Evaluates saved model & tokenizer on external data
    ├── c1_lstm_model_acc_0.951.keras   # Copy of trained model used for evaluation
    ├── c1_tokenizer.pkl                # Copy of fitted tokenizer used for evaluation
    ├── hotel_reviews.csv               # Exported 515k dataset (ignored by Git)
    ├── my_dataset/                     # Hugging Face Arrow dataset cache (ignored by Git)
    └── output/
        ├── output.txt                  # Full console log of external evaluation run
        ├── confusion matrix.png        # External test confusion matrix
        ├── ROC curve.png               # External test ROC curve
        └── precision recall.png        # External test Precision-Recall curve
```

---

## Pipeline Overview

### 1. Training Dataset & Balancing (`download_dataset.py` & `main.py`)
- **Source:** [`krimits/hotel-review-nlp-frozen-splits`](https://huggingface.co/datasets/krimits/hotel-review-nlp-frozen-splits) via Hugging Face `datasets`.
- **Original Size:** `147,140` reviews (`114,352` positive, `32,788` negative), 0 null values.
- **Class Balancing:** Downsamples positive reviews to `35,000` (`random_state=42`) and retains all `32,788` negative reviews, yielding **`67,788` balanced samples**.
- **Label Encoding:** `LabelEncoder` maps `negative -> 0` and `positive -> 1`.
- **Stratified Split:**
  - **Training:** `43,384` samples (`64.00%`)
  - **Validation:** `10,846` samples (`16.00%`)
  - **Testing:** `13,558` samples (`20.00%`)

### 2. Text Preprocessing (`main.py`)
Every review passes through the following NLTK pipeline:
1. Convert to lowercase.
2. Tokenize words with `nltk.word_tokenize`.
3. Remove tokens composed solely of punctuation.
4. Assign part-of-speech tags with `nltk.pos_tag`.
5. Lemmatize each token using `WordNetLemmatizer` mapped to WordNet POS tags (`ADJ`, `VERB`, `NOUN`, `ADV`).

Texts are then converted to integer sequences using a Keras `Tokenizer` fitted **only on the training split** and post-padded/truncated to `maxlen = 150`.

### 3. Model Architecture & Training
- **Reproducibility:** `SEED = 42` with `tf.keras.utils.set_random_seed(42)` and `tf.config.experimental.enable_op_determinism()`.
- **Architecture:**
  1. `Input(shape=(150,))`
  2. `Embedding(input_dim=vocab_size + 1, output_dim=128, mask_zero=True)` (`2,204,032` params)
  3. `LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.0)` (`49,408` params)
  4. `Dense(1, activation='sigmoid')` (`65` params)
  - **Total Trainable Parameters:** `2,253,505` (`8.60 MB`)
- **Compilation & Callbacks:**
  - Optimizer: `adam`, Loss: `binary_crossentropy`, Metric: `acc`
  - `batch_size = 128`, max `epochs = 6`
  - `EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)` (stopped at Epoch 5, restoring best weights from Epoch 3 with `val_loss = 0.1488`, `val_acc = 0.9527`).

---

## Results

### Internal Test Set (`13,558` reviews)
From `Output/output.txt`:

| Metric | Score |
| :--- | :--- |
| **Test Loss** | `0.1495` |
| **Accuracy** | `95.05%` (`0.9505`) |
| **Precision** | `0.9564` |
| **Recall** | `0.9473` |
| **F1-Score** | `0.9518` |

Per-class breakdown:
- **Negative (`6,558` samples):** Precision `0.9443`, Recall `0.9539`, F1 `0.9491`
- **Positive (`7,000` samples):** Precision `0.9564`, Recall `0.9473`, F1 `0.9518`

### External Generalization Test (`test with another dataset Last/`)
Evaluated on [`Dricz/515k-Hotel-Reviews-In-Europe`](https://huggingface.co/datasets/Dricz/515k-Hotel-Reviews-In-Europe) (`515,738` raw rows). Positive and negative review columns were extracted separately (excluding `"No Positive"`, `"No Negative"`, and empty entries) and shuffled, producing **`866,608` unseen reviews** (`479,609` positive, `386,999` negative).

From `test with another dataset Last/output/output.txt`:

| Metric | Score |
| :--- | :--- |
| **Test Loss** | `0.2064` |
| **Accuracy** | `92.77%` (`0.9277`) |
| **Precision** | `0.9366` |
| **Recall** | `0.9325` |
| **F1-Score** | `0.9345` |
| **ROC AUC** | `0.9723` |
| **Average Precision (PR AUC)** | `0.9786` |

- **Correct Predictions:** `803,937 / 866,608` (`92.77%`)
- **Incorrect Predictions:** `62,671 / 866,608` (`7.23%`)

---

## Setup & Usage

### Prerequisites
- Python 3.12 (or compatible Python 3.x)
- Dependencies:
  ```bash
  pip install tensorflow pandas numpy scikit-learn nltk matplotlib seaborn datasets
  ```
- Required NLTK resources (uncomment the `nltk.download(...)` lines in `main.py` on first run):
  - `punkt` / `punkt_tab`
  - `wordnet`
  - `omw-1.4`
  - `averaged_perceptron_tagger_eng`

### 1. Train & Evaluate on the Primary Dataset
1. Download and export the dataset to `hotel_reviews.csv`:
   ```bash
   python download_dataset.py
   ```
   *(Note: Ensure `load_dataset` is imported in `download_dataset.py`: `from datasets import load_dataset, load_from_disk, concatenate_datasets`.)*
2. Run the training and evaluation pipeline:
   ```bash
   python main.py
   ```
   This saves `c1_tokenizer.pkl` and `c1_lstm_model_acc_<acc>.keras` and displays the Confusion Matrix, ROC Curve, and Training/Validation Accuracy & Loss plots.

### 2. Evaluate on the External 515k Hotel Reviews Dataset
1. Navigate to the external test directory and download the dataset:
   ```bash
   cd "test with another dataset Last"
   python download_dataset.py
   ```
2. Run evaluation using the saved model and tokenizer:
   ```bash
   python main.py
   ```
