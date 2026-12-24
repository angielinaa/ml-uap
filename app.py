import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from phishing import PhishingPredictor

st.set_page_config(page_title="PhishGuard", page_icon="🛡", layout="wide")
css = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def result_card(p, threshold):
    bad = p >= threshold
    kind, icon = ("bad", "&#9888;") if bad else ("good", "&#10004;")
    title = "Likely phishing" if bad else "Likely legitimate"
    note = ("Do not click links or share your data." if bad
            else "Still check the sender before you act.")
    st.markdown(
        f'<div class="result {kind}"><div class="result-head"><span>{icon} {title}</span>'
        f'<b>{p:.1%}</b></div><div class="bar"><i style="width:{p * 100:.1f}%"></i></div>'
        f'<p>Phishing probability. {note}</p></div>', unsafe_allow_html=True)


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
st.markdown(
    '<div class="hero"><h1>&#128737; PhishGuard</h1>'
    '<p>Paste an email and check whether it looks like phishing.</p></div>',
    unsafe_allow_html=True)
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
            result_card(p, threshold)
            words = predictor.top_words(text)
            if words:
                chips = "".join(f"<span>{html.escape(w)}</span>" for w, _ in words)
                st.markdown('<p class="label">Suspicious words (TF-IDF baseline)</p>'
                            f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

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