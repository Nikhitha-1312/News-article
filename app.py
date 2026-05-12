import streamlit as st
import pickle
import re
from nltk.corpus import stopwords

# Load files
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

# Stopwords
sw = stopwords.words('english')

# Text cleaning
def clean(text):

    text = text.lower()

    text = re.sub(r'[^A-Za-z]', ' ', text)

    text = " ".join([word for word in text.split() if word not in sw])

    return text

# Title
st.title("News Classification App")

# User input
text = st.text_area("Enter News Text")

# Prediction
if st.button("Predict"):

    cleaned = clean(text)

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)

    st.success(f"Predicted Category: {prediction[0]}")
