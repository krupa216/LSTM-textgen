
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("model/lstm_model.h5")
tokenizer = pickle.load(open("model/tokenizer.pkl","rb"))

max_len = 10

def generate_text(seed_text,next_words=20):

    for _ in range(next_words):

        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list],maxlen=max_len-1,padding='pre')

        predicted = model.predict(token_list,verbose=0)
        predicted_word = ""

        for word,index in tokenizer.word_index.items():
            if index == predicted.argmax():
                predicted_word = word
                break

        seed_text += " " + predicted_word

    return seed_text
