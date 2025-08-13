import numpy as np
import torch
from typing import List, Union
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
    pipeline,
)


def _device():
    return torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


class HfSequenceClassificationTarget:
    """
    Wrap a HuggingFace sequence classification model.

    Example model_ids:
    - textattack/roberta-base-imdb
    - textattack/deberta-v3-small-imdb
    - cardiffnlp/twitter-roberta-base-sentiment
    """

    def __init__(self, model_id: str, max_length: int = 256, batch_size: int = 64, amp: bool = True):
        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = _device()
        self.amp = amp and (self.device.type == 'cuda')
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.num_labels = int(self.model.config.num_labels)

    def predict_proba_texts(self, texts: Union[str, List[str]]) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                chunk = texts[i:i + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt',
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                if self.amp:
                    with torch.cuda.amp.autocast(dtype=torch.float16):
                        logits = self.model(**enc).logits
                else:
                    logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.detach().cpu().numpy())
        return np.vstack(all_probs)

    def predict_texts(self, texts: List[str]) -> np.ndarray:
        probs = self.predict_proba_texts(texts)
        return probs.argmax(axis=1)


class ZeroShotTarget:
    """
    Zero-shot classification using an NLI model (e.g., bart-large-mnli).
    Labels default to ['negative','positive'].
    """

    def __init__(self, model_id: str = 'facebook/bart-large-mnli', candidate_labels=None):
        self.labels = candidate_labels or ['negative', 'positive']
        self.pipe = pipeline('zero-shot-classification', model=model_id, device=0 if torch.cuda.is_available() else -1)

    def predict_proba_texts(self, texts: List[str]) -> np.ndarray:
        outputs = self.pipe(texts, candidate_labels=self.labels)
        if isinstance(outputs, dict):
            outputs = [outputs]
        # Ensure ordering matches self.labels
        all_probs = []
        for out in outputs:
            label_to_score = {lbl: scr for lbl, scr in zip(out['labels'], out['scores'])}
            all_probs.append([label_to_score.get(lbl, 0.0) for lbl in self.labels])
        return np.array(all_probs)

    def predict_texts(self, texts: List[str]) -> np.ndarray:
        probs = self.predict_proba_texts(texts)
        return probs.argmax(axis=1)


class GPTNeoPromptTarget:
    """
    Causal-LM-based sentiment via prompt scoring on first-token probabilities for
    ' positive' vs ' negative'. This is a lightweight proxy for black-box LMs.
    """

    def __init__(self, model_id: str = 'EleutherAI/gpt-neo-125M', max_length: int = 256):
        self.model_id = model_id
        self.device = _device()
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        # Cache label token ids (first tokens only)
        self.pos_tokens = self.tokenizer.encode(' positive', add_special_tokens=False)
        self.neg_tokens = self.tokenizer.encode(' negative', add_special_tokens=False)
        self.pos_first = self.pos_tokens[0] if len(self.pos_tokens) > 0 else None
        self.neg_first = self.neg_tokens[0] if len(self.neg_tokens) > 0 else None

    def _prompt(self, text: str) -> str:
        return f"Review: {text}\nSentiment:"

    def predict_proba_texts(self, texts: List[str]) -> np.ndarray:
        prob_list = []
        for t in texts:
            prompt = self._prompt(t)
            enc = self.tokenizer(
                prompt,
                truncation=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                out = self.model(**enc)
                logits = out.logits  # [B, T, V]
            last_logits = logits[0, -1]  # [V]
            probs = torch.softmax(last_logits, dim=-1)

            if self.pos_first is None or self.neg_first is None:
                # Fallback: equal probs if tokenization failed
                p_pos = 0.5
                p_neg = 0.5
            else:
                p_pos = float(probs[self.pos_first].item())
                p_neg = float(probs[self.neg_first].item())

            # Normalize to sum to 1 over the two labels
            s = p_pos + p_neg
            if s <= 0:
                prob_list.append([0.5, 0.5])
            else:
                prob_list.append([p_neg / s, p_pos / s])  # [neg, pos]

        return np.array(prob_list)

    def predict_texts(self, texts: List[str]) -> np.ndarray:
        probs = self.predict_proba_texts(texts)
        return probs.argmax(axis=1)
