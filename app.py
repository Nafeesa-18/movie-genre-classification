import streamlit as st
import pickle

# Load saved files
model = pickle.load(open("saved_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Streamlit UI
st.title("Movie Genre Classification")

st.write("Enter movie plot/story below")

user_input = st.text_area("Movie Plot")

if st.button("Predict Genre"):

    input_tfidf = vectorizer.transform([user_input])

    prediction = model.predict(input_tfidf)

    st.success(f"Predicted Genre: {prediction[0]}")