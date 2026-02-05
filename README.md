# Sentiment Classification with RNN (LSTM) using Keras

This notebook demonstrates how to build a **sentiment analysis model** using **Recurrent Neural Networks (RNNs) with LSTM layers** in TensorFlow/Keras. The model is trained on the IMDB movie reviews dataset and can predict whether a review is **positive or negative**.

---

## Dataset

We use the **IMDB dataset** available in `tensorflow.keras.datasets.imdb`. Key points:

- Only the top **30,000 most frequent words** are used (`num_words=30000`)
- Reviews are **padded to a maximum length of 100 words** for uniform input
- Dataset is already split into training and test sets
```python
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence

(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=30000)
x_train = sequence.pad_sequences(x_train, maxlen=100)
x_test = sequence.pad_sequences(x_test, maxlen=100)
```

---

## Model Architecture

The model is a Sequential Keras model consisting of:

### Embedding Layer
- Input dimension: 30000 (vocabulary size)
- Output dimension: 64
- Converts integer sequences into dense word vectors

### LSTM Layer
- 128 units
- Dropout: 0.2
- Recurrent dropout: 0.2

### Dense Layer
- Single neuron
- Activation: sigmoid for binary classification
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(30000, 64))
model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])
```

---

## Training

The model is trained for 15 epochs with a batch size of 32:
```python
model.fit(x_train, y_train,
          batch_size=32,
          epochs=15,
          verbose=2,
          validation_data=(x_test, y_test))
```

---

## Testing and Predictions

To test a new review, the text is converted to a sequence using the IMDB word index, padded, and then passed to the model for prediction:
```python
from tensorflow.keras.preprocessing.sequence import pad_sequences

new_review = "I expected more, but it wasn't terrible"

# Convert text to integer sequence
def text_to_sequence(text):
    tokens = text.lower().split()
    seq = []
    for word in tokens:
        idx = word_index.get(word, 2)  # 2 = OOV token
        if idx < num_words:
            seq.append(idx + 3)  # Keras reserves 0-3
    return seq

seq = text_to_sequence(new_review)
seq = pad_sequences([seq], maxlen=100)
prediction = model.predict(seq)
pred_class = (prediction > 0.5).astype("int32")

print("Raw output:", prediction)
print("Predicted class:", pred_class[0][0])
```

**Output:**
- `0` = Negative review
- `1` = Positive review

---

## Evaluation

Evaluate model on the test set:
```python
score, acc = model.evaluate(x_test, y_test,
                            batch_size=32,
                            verbose=2)
print('Test score:', score)
print('Test accuracy:', acc)
```

---

## Notes / Tips

- Increasing embedding dimensions or LSTM units may improve accuracy but will increase memory usage
- Padding sequences to a larger `maxlen` allows the model to capture more context but also increases computation
- Use `dropout` and `recurrent_dropout` to reduce overfitting
- This setup is suitable for a T4 GPU in Google Colab

---

## Requirements
```bash
pip install tensorflow numpy
```

---

## License

MIT License

---

## Author

Your Name / GitHub Username
