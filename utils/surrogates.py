from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import AutoTokenizer, AutoModel


@dataclass
class SurrogateConfig:
    max_features: int = 20000
    max_length: int = 256
    c_reg: float = 1.0


class BaseSurrogate:
    def fit(self, texts: List[str], y_proba: np.ndarray):
        raise NotImplementedError

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


class TfidfLogRegSurrogate(BaseSurrogate):
    """
    Lightweight surrogate using TF-IDF + Logistic Regression.
    Trained on pseudo-labels from the target model.
    """

    def __init__(self, config: Optional[SurrogateConfig] = None):
        self.cfg = config or SurrogateConfig()
        self.vec = TfidfVectorizer(max_features=self.cfg.max_features, stop_words='english')
        self.clf = LogisticRegression(max_iter=200, C=self.cfg.c_reg, n_jobs=None)

    def fit(self, texts: List[str], y_proba: np.ndarray):
        X = self.vec.fit_transform(texts)
        y = y_proba.argmax(axis=1)
        w = y_proba.max(axis=1)  # confidence as sample weight
        self.clf.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self.vec.transform(texts)
        return self.clf.predict_proba(X)


class HFEmbeddingLogRegSurrogate(BaseSurrogate):
    """
    Stronger surrogate: frozen HF encoder (e.g., roberta-base) pooled embeddings + Logistic Regression.
    """

    def __init__(self, encoder_id: str = 'roberta-base', config: Optional[SurrogateConfig] = None, batch_size: int = 128, amp: bool = True):
        self.cfg = config or SurrogateConfig()
        self.encoder_id = encoder_id
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.amp = amp and (self.device.type == 'cuda')
        self.batch_size = batch_size
        self.tok = AutoTokenizer.from_pretrained(encoder_id, use_fast=True)
        self.enc = AutoModel.from_pretrained(encoder_id).to(self.device).eval()
        self.clf = LogisticRegression(max_iter=200, C=self.cfg.c_reg)

    def _embed(self, texts: List[str]) -> np.ndarray:
        feats_all = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i:i + self.batch_size]
                batch = self.tok(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.cfg.max_length,
                    return_tensors='pt'
                )
                batch = {k: v.to(self.device) for k, v in batch.items()}
                if self.amp:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        out = self.enc(**batch)
                else:
                    out = self.enc(**batch)
                hidden = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
                if self.tok.cls_token_id is not None:
                    feats = hidden[:, 0]
                else:
                    feats = hidden.mean(dim=1)
                feats_all.append(feats.detach().cpu())
        return torch.cat(feats_all, dim=0).numpy()

    def fit(self, texts: List[str], y_proba: np.ndarray):
        X = self._embed(texts)
        y = y_proba.argmax(axis=1)
        w = y_proba.max(axis=1)
        self.clf.fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self._embed(texts)
        return self.clf.predict_proba(X)
