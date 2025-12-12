import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st


# tải imdb dataset
word_index = imdb.get_word_index()
reverse_word_index = {
    value: key
    for key, value in word_index.items()
}

#load model
model = load_model("model_rnn_imdb.h5")


#
def decode_review(encoded_review):
    return " ".join([reverse_word_index.get(i - 3, "?") for i in encoded_review])

def preprocessing_text(text):
  words = text.lower().split()
  encoded_review = [word_index.get(word, 2) + 3 for word in words]
  padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
  return padded_review

# tạo hàm dự đoán
def predict_sentiment(review):
  encoded_review = preprocessing_text(review)
  conf = model.predict(encoded_review)[0][0]
  if conf > 0.5:
    return "Positive", conf
  else:
    return "Negative", conf
  
# streamlit app
st.title("Web nhận diện cảm xúc")
st.write("Vui lòng nhập một nhận xét để biết nó là tích cực hay tiêu cực")

#usern input
user_input = st.text_area("Nhập Review bằng tiếng anh nhé, nhập tiếng việt đéo đúng thì phải chịuuu")

if st.button("Classify"):
  if not user_input or not user_input.strip():
    st.warning("Vui lòng nhập nội dung trước khi bấm Classify.")
  else:
    prediction, conf = predict_sentiment(user_input)
    # hiển thị kết quả
    st.write(f"Dự đoán: {prediction}")
    st.write(f"Độ chính xác: {conf}")
else:
   st.write("")







