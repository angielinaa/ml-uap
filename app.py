import os

import pandas as pd
import streamlit as st

from phishing import PhishingPredictor

st.set_page_config(page_title="PhishGuard", page_icon="🛡", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def load():
    predictor = PhishingPredictor("artifacts")
    source = "artifacts/distilbert"
    if not os.path.exists(source):
        try:
            source = st.secrets["HF_REPO"]
        except Exception:
            source = None
    if source:
        try:
            predictor.load_bert(source)
        except Exception as error:
            st.warning(f"DistilBERT unavailable: {error}")
    return predictor


predictor = load()
st.title("🛡 PhishGuard: Phishing Email Detector")
model = st.sidebar.selectbox("Model", predictor.models, index=len(predictor.models) - 1)
threshold = st.sidebar.slider("Phishing threshold", 0.1, 0.9, 0.5, 0.05)
st.sidebar.caption("Trained on older English emails. Always verify suspicious messages yourself.")

single, batch, performance = st.tabs(["Check email", "Batch CSV", "Model performance"])

with single:
    subject = st.text_input("Subject")
    body = st.text_area("Email body", height=220)
    if st.button("Analyze", type="primary"):
        text = f"{subject}\n{body}".strip()
        if not predictor.clean(text):
            st.warning("Please enter the email text.")
        else:
            p = float(predictor.predict([text], model)[0])
            if p >= threshold:
                st.error("Likely PHISHING: do not click links or share data.")
            else:
                st.success("Likely LEGITIMATE")
            st.metric("Phishing probability", f"{p:.1%}")
            st.progress(p)
            words = predictor.top_words(text)
            if words:
                st.caption("Suspicious words according to the TF-IDF baseline")
                st.bar_chart(pd.DataFrame(words, columns=["word", "score"]).set_index("word"))

with batch:
    file = st.file_uploader("CSV with 'subject' and/or 'body' columns (max 500 rows)", type="csv")
    if file:
        try:
            df = pd.read_csv(file).head(500)
        except Exception as error:
            st.error(f"Could not read the CSV: {error}")
            st.stop()
        cols = [c for c in ("subject", "body") if c in df.columns]
        if not cols or df.empty:
            st.error("The CSV needs rows and a 'subject' or 'body' column.")
        else:
            texts = df[cols].fillna("").astype(str).agg("\n".join, axis=1).tolist()
            df["phishing_probability"] = predictor.predict(texts, model)
            df["prediction"] = ["Phishing" if p >= threshold else "Legitimate"
                                for p in df["phishing_probability"]]
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False), "predictions.csv")

with performance:
    if os.path.exists("assets/metrics.csv"):
        st.dataframe(pd.read_csv("assets/metrics.csv", index_col=0))
    for image in ("comparison.png", "roc.png", "eda.png"):
        if os.path.exists(f"assets/{image}"):
            st.image(f"assets/{image}")
