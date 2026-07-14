import streamlit as st
import joblib

st.set_page_config(page_title="Topic Classifier", page_icon="🧭", layout="centered")

tfidf = joblib.load('tfidf.joblib')
nmf = joblib.load('nmf.joblib')
normalizer = joblib.load('normalizer.joblib')

categories = ["Sports", "Computer Hardware", "Religion", "Encryption / Security", "Politics / Guns"]

def classify_topic(text):
    articles = tfidf.transform([text])
    X_transformed = nmf.transform(articles)
    X_norm = normalizer.transform(X_transformed)
    return X_norm[0]

st.title("🧭 NMF Topic Classifier")
st.caption("Unsupervised topic discovery on 20,000+ newsgroup posts using TF-IDF + NMF. "
           "Enter a sentence below and see how it scores across 5 discovered topics.")

text = st.text_input("Enter a sentence", placeholder="e.g. The quarterback threw a touchdown pass")

if text:
    scores = classify_topic(text)
    top_idx = scores.argmax()

    st.subheader(f"Top match: **{categories[top_idx]}** ({scores[top_idx]*100:.1f}%)")

    for category, score in zip(categories, scores):
        pct = score * 100
        label = f"**{category}**" if category == categories[top_idx] else category
        st.write(f"{label} — {pct:.1f}%")
        st.progress(min(int(pct), 100))