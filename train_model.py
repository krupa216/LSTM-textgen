
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import pickle

data = open("dataset/story.txt").read()

tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])

total_words = len(tokenizer.word_index) + 1

input_sequences = []

for line in data.split("\n"):
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        n_gram = token_list[:i+1]
        input_sequences.append(n_gram)

max_len = max([len(x) for x in input_sequences])

input_sequences = pad_sequences(input_sequences, maxlen=max_len, padding='pre')

X = input_sequences[:,:-1]
y = input_sequences[:,-1]

model = Sequential()
model.add(Embedding(total_words,100,input_length=max_len-1))
model.add(LSTM(150))
model.add(Dense(total_words,activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy',optimizer='adam')

model.fit(X,y,epochs=100,verbose=1)

model.save("model/lstm_model.h5")
pickle.dump(tokenizer,open("model/tokenizer.pkl","wb"))

print("Model trained and saved!")
