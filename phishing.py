"""Shared preprocessing, model and inference code (notebook + Streamlit app)."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn


class TextCleaner:
    """Cleaning rules that also reduce source-specific shortcuts."""

    def __call__(self, text: str) -> str:
        text = str(text)
        # drop quoted replies (typical of mailing lists), unless nothing is left
        kept = "\n".join(l for l in text.splitlines()
                         if not l.lstrip().startswith(">") and not l.rstrip().endswith("wrote:"))
        text = (kept if kept.strip() else text).lower()
        text = re.sub(r"<[^>\n]{1,200}>", " ", text)          # html tags
        text = re.sub(r"(https?://|www\.)\S+", " urltoken ", text)
        text = re.sub(r"\S+@\S+", " emailtoken ", text)
        text = re.sub(r"\d+", " numtoken ", text)
        text = re.sub(r"[^\w$!?.,']+|_+", " ", text)
        return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list:
    return re.findall(r"[\w']+|[$!?]", text)


class Vocabulary:
    PAD, UNK = 0, 1

    def __init__(self, stoi: dict, max_len: int):
        self.stoi, self.max_len = stoi, max_len

    def encode(self, texts):
        ids = torch.zeros(len(texts), self.max_len, dtype=torch.long)
        for i, t in enumerate(texts):
            seq = [self.stoi.get(w, self.UNK) for w in tokenize(t)[: self.max_len]] or [self.UNK]
            ids[i, : len(seq)] = torch.tensor(seq)
        return {"ids": ids}


class BiLSTMNet(nn.Module):
    def __init__(self, vocab_size, emb=128, hidden=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, 64),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, ids):
        mask = ids != 0
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(ids), lengths, batch_first=True, enforce_sorted=False)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            self.lstm(packed)[0], batch_first=True, total_length=ids.size(1))
        m = mask.unsqueeze(-1)
        mean = (out * m).sum(1) / m.sum(1)
        peak = out.masked_fill(~m, torch.finfo(out.dtype).min).max(1).values
        return self.head(torch.cat([mean, peak], dim=1))


@torch.no_grad()
def predict_torch(model, encode, texts, device="cpu", batch_size=64):
    """Return P(phishing) for each cleaned text."""
    model.eval().to(device)
    probs = []
    for i in range(0, len(texts), batch_size):
        x = {k: v.to(device) for k, v in encode(list(texts[i:i + batch_size])).items()}
        out = model(**x)
        logits = getattr(out, "logits", out)
        probs.append(logits.float().softmax(1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


class PhishingPredictor:
    """Loads exported artifacts and serves predictions."""

    def __init__(self, folder="artifacts"):
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text())
        self.clean = TextCleaner()
        self.tfidf = joblib.load(folder / "tfidf_logreg.joblib")
        ckpt = torch.load(folder / "bilstm.pt", map_location="cpu")
        self.vocab = Vocabulary(ckpt["stoi"], ckpt["max_len"])
        self.bilstm = BiLSTMNet(len(ckpt["stoi"]) + 2, **ckpt["params"])
        self.bilstm.load_state_dict(ckpt["state"])
        self.bert = self.bert_tok = None

    def load_bert(self, source):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.bert_tok = AutoTokenizer.from_pretrained(source)
        self.bert = AutoModelForSequenceClassification.from_pretrained(source)

    @property
    def models(self):
        names = ["TF-IDF + LogReg", "Bi-LSTM"]
        return names + ["DistilBERT", "Ensemble"] if self.bert is not None else names

    def _bert_encode(self, texts):
        return dict(self.bert_tok(texts, truncation=True, padding=True,
                                  max_length=self.cfg["bert_max_len"], return_tensors="pt"))

    def predict(self, texts, model="Bi-LSTM"):
        texts = [self.clean(t) for t in texts]
        if model == "TF-IDF + LogReg":
            return self.tfidf.predict_proba(texts)[:, 1]
        if model == "Bi-LSTM":
            return predict_torch(self.bilstm, self.vocab.encode, texts)
        bert = predict_torch(self.bert, self._bert_encode, texts, batch_size=16)
        if model == "DistilBERT":
            return bert
        w = self.cfg["ensemble_weight_bert"]
        return w * bert + (1 - w) * predict_torch(self.bilstm, self.vocab.encode, texts)

    def top_words(self, text, k=8):
        """Words pushing the TF-IDF baseline towards phishing."""
        vec, clf = self.tfidf.named_steps["tfidf"], self.tfidf.named_steps["clf"]
        x = vec.transform([self.clean(text)])
        names = vec.get_feature_names_out()
        scores = sorted(((names[i], float(v * clf.coef_[0][i])) for i, v in zip(x.indices, x.data)),
                        key=lambda p: -p[1])
        return [(w, s) for w, s in scores[:k] if s > 0]
