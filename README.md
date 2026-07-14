# NMF Topic Classifier

A deployed web app that discovers and classifies text topics using NMF (Non-negative Matrix Factorization) and TF-IDF. Paste in any sentence or short passage and get back a confidence score for each of 5 discovered topics — not just a single predicted label.

**Live app:** [nmf-topic-classifier.streamlit.app]([https://nmf-topic-classifier-xxxxx.streamlit.app](https://nmf-topic-classifier-pmdavborlyfx9j2wfnuszt.streamlit.app/)) 

## Overview

This project trains an unsupervised topic model on the 20 Newsgroups dataset (18,846 posts across 20 categories) using TF-IDF + NMF, persists the fitted model with `joblib`, and serves it through a Streamlit interface deployed publicly on Streamlit Community Cloud. It demonstrates the full path from a trained model in a notebook to a live, usable tool — not just an offline analysis.

## Dataset

| Property | Value |
|---|---|
| Source | 20 Newsgroups (`sklearn.datasets.fetch_20newsgroups`) |
| Documents | 18,846 |
| Original categories | 20 |
| Discovered topics (NMF) | 5 |
| Vocabulary size | Top 10,000 TF-IDF features |

## Approach

1. **Load data** — fetch the full 20 Newsgroups corpus (all subsets combined).
2. **TF-IDF vectorization** — convert raw text to numerical features, filtering standard English stop words plus custom email-header noise (`edu`, `nntp`, `organization`, etc.), capped at the top 10,000 words by importance.
3. **NMF topic discovery** — decompose the TF-IDF matrix into 5 topics, each defined by its highest-weighted words. NMF is a natural fit here since TF-IDF values are non-negative and NMF produces interpretable, additive topic components.
4. **Document recommender** — normalize topic-mixture vectors and use cosine similarity to find documents with similar topic composition.
5. **t-SNE visualization** — project all documents to 2D, colored by dominant topic, as a visual sanity check on topic separability.
6. **Persistence** — save the fitted `TfidfVectorizer`, `NMF`, and `Normalizer` objects with `joblib`, so new text can be transformed at inference time without ever re-fitting on deployment.
7. **Deployment** — wrap the load → transform → transform → transform pipeline in a Streamlit interface and deploy publicly.

## Results

Five reproducible topics emerged from unlabeled data (fixed `random_state=42`):

| Topic | Top words | Interpretation |
|---|---|---|
| 0 | game, team, games, hockey, players | **Sports** |
| 1 | windows, drive, dos, card, scsi | **Computer Hardware** |
| 2 | god, jesus, bible, christian, christians | **Religion** |
| 3 | key, clipper, chip, encryption, keys | **Encryption / Security** |
| 4 | people, don, just, like, think | **Politics / Guns** (weakest — a catch-all of generic conversational words mixed with genuine political signal) |

The recommender correctly retrieves topically-similar documents: querying a religion post returns five other religion posts at ~0.99 cosine similarity.

A key finding during deployment testing: short queries (a single sentence, rather than a full newsgroup post) are noisier to classify than the training documents. With only a handful of surviving TF-IDF words after stop-word removal, NMF has far less signal to work with, so scores can spread across multiple topics even when a human reader would confidently pick one. This is an inherent limitation of TF-IDF + NMF on short text, not a deployment bug.

## Key Takeaways

- **Fit once, transform many:** the trained TF-IDF vectorizer, NMF model, and normalizer are persisted once and reused at inference time via `transform()` — never re-fit on new input. This mirrors the train/test leakage-prevention principle applied to a deployment context.
- **NMF gives a distribution, not a label:** every topic has some weight for every word; the app surfaces all 5 confidence scores rather than collapsing to a single predicted topic, which better reflects what NMF actually models.
- **Short text is a genuine edge case:** the model performs best on longer, richer input, since it was trained on full-length newsgroup posts.

## Tools & Libraries

- Python
- scikit-learn (`TfidfVectorizer`, `NMF`, `Normalizer`, `TSNE`)
- NumPy
- joblib (model persistence)
- Streamlit (web interface + deployment)
- matplotlib (t-SNE visualization, notebook only)

## How to Run Locally

```bash
git clone https://github.com/MohamedChaker-bha/nmf-topic-classifier.git
cd nmf-topic-classifier
pip install -r requirements.txt
streamlit run app.py
```

The app loads the pre-trained `tfidf.joblib`, `nmf.joblib`, and `normalizer.joblib` files included in this repo — no retraining required. To retrain from scratch or explore the full analysis (recommender, t-SNE), open `topic_discovery_nmf.ipynb`.

## Author

**Mohamed Chaker Iben Hadj Amor**
- GitHub: [github.com/MohamedChaker-bha](https://github.com/MohamedChaker-bha)
- LinkedIn: [linkedin.com/in/mohamed-chaker-iben-hadj-amor](https://linkedin.com/in/mohamed-chaker-iben-hadj-amor)
