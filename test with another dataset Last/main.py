
# ==========================================
# 1. Imports
# ==========================================

import string
import pickle
import numpy as np
import pandas as pd
import nltk
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# 2. NLTK Resources
# ==========================================

# nltk.download('punkt')
# nltk.download('punkt_tab')
# nltk.download('wordnet')
# nltk.download('omw-1.4')
# nltk.download('averaged_perceptron_tagger_eng')

# ==========================================
# 3. Load New Dataset
# ==========================================

reviews_df = pd.read_csv("hotel_reviews.csv")

print("Original Dataset Shape:", reviews_df.shape)

# ==========================================
# 4. Extract Positive Reviews
# ==========================================

positive_df = reviews_df[
    reviews_df["Positive_Review"].notna()
].copy()

positive_df["Positive_Review"] = (
    positive_df["Positive_Review"].astype(str).str.strip()
)

positive_df = positive_df[
    (positive_df["Positive_Review"].str.casefold() != "no positive") &
    (positive_df["Positive_Review"] != "")
].copy()

positive_df = positive_df[["Positive_Review"]]

positive_df.rename(
    columns={"Positive_Review": "text"},
    inplace=True
)

positive_df["label"] = 1

# ==========================================
# 5. Extract Negative Reviews
# ==========================================

negative_df = reviews_df[
    reviews_df["Negative_Review"].notna()
].copy()

negative_df["Negative_Review"] = (
    negative_df["Negative_Review"].astype(str).str.strip()
)

negative_df = negative_df[
    (negative_df["Negative_Review"].str.casefold() != "no negative") &
    (negative_df["Negative_Review"] != "")
].copy()

negative_df = negative_df[["Negative_Review"]]

negative_df.rename(
    columns={"Negative_Review": "text"},
    inplace=True
)

negative_df["label"] = 0

# ==========================================
# 6. Combine Both Datasets
# ==========================================

new_reviews_df = pd.concat(
    [positive_df, negative_df],
    ignore_index=True
)

# Shuffle Dataset
new_reviews_df = new_reviews_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("\nNew Dataset Shape:", new_reviews_df.shape)

print("\nLabel Distribution:")
print(new_reviews_df["label"].value_counts())

print("\nDataset Preview:")
print(new_reviews_df.head())

# ==========================================
# 7. Load Saved Tokenizer
# ==========================================

with open("c1_tokenizer.pkl", "rb") as file:
    word_tokenizer = pickle.load(file)

print("\nTokenizer Loaded Successfully!")

# ==========================================
# 8. Load Saved Model
# ==========================================

model = load_model("c1_lstm_model_acc_0.951.keras")

print("\nModel Loaded Successfully!")

model.summary()

# ==========================================
# 9. Preprocessing
# ==========================================

lemmatizer = WordNetLemmatizer()

punctuation = set(string.punctuation)

def get_wordnet_pos(tag):
    return {
        'J': wordnet.ADJ,
        'V': wordnet.VERB,
        'N': wordnet.NOUN,
        'R': wordnet.ADV
    }.get(tag[0], wordnet.NOUN)


def preprocessing(text):

    text = str(text).lower()

    # Tokenization
    words = nltk.word_tokenize(text)

    # Remove punctuation
    words = [
        word for word in words
        if not all(char in punctuation for char in word)
    ]

    # POS Tagging
    pos_tags = nltk.pos_tag(words)

    # Lemmatization
    lemmatized_words = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]

    return ' '.join(lemmatized_words)


print("\nApplying Preprocessing...")

new_reviews_df["text"] = new_reviews_df["text"].apply(preprocessing)

print("Preprocessing Completed!")

# ==========================================
# 10. Convert Text To Sequences
# ==========================================

X = new_reviews_df["text"]
y = new_reviews_df["label"].values

X_sequences = word_tokenizer.texts_to_sequences(X)

# Same maxlen used during training
maxlen = 150

X_padded = pad_sequences(
    X_sequences,
    padding="post",
    maxlen=maxlen
)

print("\nInput Shape:", X_padded.shape)
print("Labels Shape:", y.shape)

# ==========================================
# 11. Evaluate Model
# ==========================================

print("\nEvaluating Model...")

evaluation = model.evaluate(
    X_padded,
    y,
    batch_size=128,
    verbose=1,
    return_dict=True
)

print("\nModel Evaluation:")
for metric, value in evaluation.items():
    print(f"{metric}: {value:.4f}")

# ==========================================
# 12. Predictions
# ==========================================

y_pred_prob = model.predict(
    X_padded,
    batch_size=128,
    verbose=1
).flatten()

y_pred = (y_pred_prob >= 0.5).astype(int)

# ==========================================
# 13. Classification Report
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        digits=4
    )
)

# ==========================================
# 14. Individual Metrics
# ==========================================

accuracy = accuracy_score(y, y_pred)

precision = precision_score(y, y_pred)

recall = recall_score(y, y_pred)

f1 = f1_score(y, y_pred)

print("\nIndividual Metrics:")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# ==========================================
# 15. Confusion Matrix
# ==========================================

cm = confusion_matrix(y, y_pred, labels=[0, 1])

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("External Dataset - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.show()

# ==========================================
# 16. ROC Curve and AUC
# ==========================================

fpr, tpr, thresholds = roc_curve(y, y_pred_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {roc_auc:.4f})"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend(loc="lower right")
plt.grid()

plt.tight_layout()
plt.show()

print("ROC AUC:", round(roc_auc, 4))

# ==========================================
# 17. Precision-Recall Curve
# ==========================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(y, y_pred_prob)
)

average_precision = average_precision_score(y, y_pred_prob)

plt.figure(figsize=(7, 5))

plt.plot(
    recall_values,
    precision_values,
    label=f"Average Precision = {average_precision:.4f}"
)

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()

print("Average Precision:", round(average_precision, 4))


# ==========================================
# 18. Actual vs Predicted Distribution
# ==========================================

results_df = pd.DataFrame({
    "Actual": y,
    "Predicted": y_pred
})

print("\nActual Distribution:")
print(results_df["Actual"].value_counts())

print("\nPredicted Distribution:")
print(results_df["Predicted"].value_counts())

# ==========================================
# 19. Show Some Predictions
# ==========================================

prediction_results = new_reviews_df.copy()

prediction_results["predicted_label"] = y_pred

prediction_results["positive_probability"] = y_pred_prob

prediction_results["predicted_sentiment"] = np.where(
    y_pred == 1,
    "Positive",
    "Negative"
)

print("\nSample Predictions:")

print(
    prediction_results[
        [
            "text",
            "label",
            "predicted_label",
            "positive_probability",
            "predicted_sentiment"
        ]
    ].sample(
        n=min(15, len(prediction_results)),
        random_state=42
    ).to_string(index=False)
)

# ==========================================
# 20. Correct vs Incorrect Predictions
# ==========================================

correct = np.sum(y == y_pred)
incorrect = np.sum(y != y_pred)

print("\nPrediction Summary:")

print("Total Reviews:", len(y))
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

print("Correct Percentage:", round(correct / len(y) * 100, 2), "%")
print("Incorrect Percentage:", round(incorrect / len(y) * 100, 2), "%")
