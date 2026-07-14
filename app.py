import joblib





tfidf = joblib.load('tfidf.joblib')




nmf = joblib.load('nmf.joblib')


normalizer = joblib.load('normalizer.joblib')

def classify_topic(text):
    articles = tfidf.transform([text])
    X_transformed = nmf.transform(articles)
    X_norm = normalizer.transform(X_transformed)
    output=""
    categories = ["Sports","Computer Hardware","Religion","Encryption / Security","Politics / Guns"]
    for category, score in zip(categories, X_norm[0]):
        output += f"{category}: {round(score * 100, 2)}%\n"
    return output

import streamlit as st

text = st.text_input("Enter a sentence")
if text:
    result = classify_topic(text)
    st.text(result)

