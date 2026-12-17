# ============================================================
# 1. IMPORTS
# ============================================================

import string
import pickle

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# nltk.download('punkt')
# nltk.download('wordnet')
# nltk.download('omw-1.4')
# nltk.download('averaged_perceptron_tagger_eng')

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

from keras.models import Sequential
from tensorflow import keras
import tensorflow as tf


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

SEED = 42

tf.keras.utils.set_random_seed(SEED)
tf.config.experimental.enable_op_determinism()


# ============================================================
# 3. LOAD DATASET
# ============================================================

reviews_df = pd.read_csv("hotel_reviews.csv")

print("\n" + "=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("\nFirst 5 Rows:")
print(reviews_df.head())

print("\nNull Values:")
print(reviews_df.isna().sum())

print("\nDataset Shape:")
print(reviews_df.shape)  # (147140, 2)

print("\nOriginal Label Distribution:")
print(reviews_df['label'].value_counts())


# ============================================================
# 4. DATASET SAMPLING
# ============================================================

positive_samples = reviews_df[reviews_df["label"] == "positive"].sample(
    n=35000,
    random_state=SEED
)

print("\nPositive Samples Shape:")
print(positive_samples.shape)


negative_samples = reviews_df[reviews_df["label"] == "negative"]

print("\nNegative Samples Shape:")
print(negative_samples.shape)


reviews_df = pd.concat([positive_samples, negative_samples])


print("\nUpdated Label Distribution:")
print(reviews_df['label'].value_counts())


reviews_df.reset_index(drop=True, inplace=True)



# ============================================================
# 5. LABEL ENCODING
# ============================================================

label_encoder = LabelEncoder()

reviews_df['label'] = label_encoder.fit_transform(reviews_df['label'])

print("\nEncoded Labels:")
print(reviews_df.head())


# ============================================================
# 6. TEXT PREPROCESSING
# ============================================================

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


reviews_df['text'] = reviews_df['text'].apply(preprocessing)

print("\nPreprocessed Text:")
print(reviews_df.head())


# ============================================================
# 7. FEATURES AND TARGET
# ============================================================

X = reviews_df['text']
y = reviews_df['label']


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)


X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=SEED,
    stratify=y_train
)


print("\n" + "=" * 50)
print("DATA SPLIT INFORMATION")
print("=" * 50)

total_samples = len(X_train) + len(X_val) + len(X_test)

print(f"\nTraining Samples:   {len(X_train)} ({len(X_train) / total_samples * 100:.2f}%)")
print(f"Validation Samples: {len(X_val)} ({len(X_val) / total_samples * 100:.2f}%)")
print(f"Testing Samples:    {len(X_test)} ({len(X_test) / total_samples * 100:.2f}%)")

# ============================================================
# 9. TOKENIZATION
# ============================================================

word_tokenizer = Tokenizer()

word_tokenizer.fit_on_texts(X_train)


X_train = word_tokenizer.texts_to_sequences(X_train)
X_val = word_tokenizer.texts_to_sequences(X_val)
X_test = word_tokenizer.texts_to_sequences(X_test)


# ============================================================
# 10. PADDING
# ============================================================

maxlen = 150

X_train = pad_sequences(
    X_train,
    padding='post',
    maxlen=maxlen
)

X_val = pad_sequences(
    X_val,
    padding='post',
    maxlen=maxlen
)

X_test = pad_sequences(
    X_test,
    padding='post',
    maxlen=maxlen
)


# ============================================================
# 11. BUILD LSTM MODEL
# ============================================================

lstm_model = Sequential()

input_layer = keras.layers.Input(shape=(maxlen,))
lstm_model.add(input_layer)

embedding_layer = keras.layers.Embedding(
    input_dim=len(word_tokenizer.word_index) + 1,
    output_dim=128,
    mask_zero=True
)

lstm_model.add(embedding_layer)

lstm_model.add(
    keras.layers.LSTM(
        64,
        return_sequences=False,
        dropout=0.3,
        recurrent_dropout=0.0
    )
)

lstm_model.add(
    keras.layers.Dense(1, activation='sigmoid')
)


# ============================================================
# 12. COMPILE MODEL
# ============================================================

lstm_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['acc']
)


print("\n" + "=" * 50)
print("MODEL SUMMARY")
print("=" * 50)

print(lstm_model.summary())


# ============================================================
# 13. MODEL TRAINING
# ============================================================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=2,
    restore_best_weights=True
)


print("\n" + "=" * 50)
print("STARTING MODEL TRAINING")
print("=" * 50)


lstm_model_history = lstm_model.fit(
    X_train,
    y_train,
    batch_size=128,
    epochs=6,
    verbose=1,
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)


# ============================================================
# 14. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 50)
print("TEST SET EVALUATION")
print("=" * 50)


score = lstm_model.evaluate(
    X_test,
    y_test,
    verbose=1
)


print("\nTest Results:")
print("-" * 30)

print(f"Test Loss:     {score[0]:.4f}")
print(f"Test Accuracy: {score[1]:.4f}")


# ============================================================
# 15. PREDICTIONS
# ============================================================

# Predict probabilities
y_pred_prob = lstm_model.predict(X_test)

# Convert probabilities to binary predictions
y_pred = (y_pred_prob >= 0.5).astype(int).flatten()


# ============================================================
# 16. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 50)
print("CLASSIFICATION REPORT")
print("=" * 50)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        digits=4
    )
)


# ============================================================
# 17. INDIVIDUAL METRICS
# ============================================================

print("\n" + "=" * 50)
print("MODEL PERFORMANCE METRICS")
print("=" * 50)


print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")


# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.show()


# ============================================================
# 19. ROC CURVE AND AUC
# ============================================================

fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)

roc_auc = auc(fpr, tpr)


plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f'ROC Curve (AUC = {roc_auc:.3f})'
)

plt.plot([0, 1], [0, 1], linestyle='--')

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend(loc="lower right")
plt.grid()

plt.tight_layout()
plt.show()


# ============================================================
# 20. TRAINING HISTORY
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))


# Accuracy
axes[0].plot(
    lstm_model_history.history['acc'],
    label='Train'
)

axes[0].plot(
    lstm_model_history.history['val_acc'],
    label='Validation'
)

axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')

axes[0].legend()
axes[0].grid()


# Loss
axes[1].plot(
    lstm_model_history.history['loss'],
    label='Train'
)

axes[1].plot(
    lstm_model_history.history['val_loss'],
    label='Validation'
)

axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')

axes[1].legend()
axes[1].grid()


plt.tight_layout()
plt.show()


# ============================================================
# 21. SAVE TOKENIZER
# ============================================================

with open("c1_tokenizer.pkl", "wb") as file:
    pickle.dump(word_tokenizer, file)


print("\n" + "=" * 50)
print("SAVING ARTIFACTS")
print("=" * 50)

print("\nTokenizer saved successfully!")


# ============================================================
# 22. SAVE LSTM MODEL
# ============================================================

# Saving the model as a h5 file for possible use later

lstm_model.save(
    f"./c1_lstm_model_acc_{round(score[1], 3)}.keras"
)

print("\nLSTM Model saved successfully!")

print("\n" + "=" * 50)
print("PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 50)