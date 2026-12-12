"""Sentiment analysis pipeline: Scikit-learn TF-IDF + VADER + LogisticRegression baseline and optional Transformer."""

import json
import logging
import re
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import (
    ARTIFACTS_DIR,
    ENABLE_TRANSFORMER,
    TRANSFORMER_LOCAL_ONLY,
    TRANSFORMER_MODEL_NAME,
)
from app.ml.datasets import get_sentiment_dataset
from app.ml.preprocessing import clean_text, tokenize_text

logger = logging.getLogger(__name__)

SENTIMENT_LABELS = ["Negative", "Neutral", "Positive"]
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "sentiment_baseline.joblib"
METRICS_ARTIFACT_PATH = ARTIFACTS_DIR / "sentiment_metrics.json"


def _extract_vader_features(texts: List[str], vader) -> List[Dict[str, Any]]:
    rows = []
    for raw in texts:
        cleaned = clean_text(raw, keep_punctuation=False)
        if vader is not None:
            scores = vader.polarity_scores(raw)
        else:
            scores = {"neg": 0.0, "neu": 1.0, "pos": 0.0, "compound": 0.0}
        has_contrast = 1.0 if re.search(r"\b(but|however|although|though|yet)\b", cleaned) else 0.0
        rows.append({
            "cleaned_text": cleaned,
            "vader_pos": float(scores["pos"]),
            "vader_neg": float(scores["neg"]),
            "vader_neu": float(scores["neu"]),
            "vader_compound": float(scores["compound"]),
            "has_contrast": has_contrast,
        })
    return rows


class SentimentAnalyzer:
    """Hybrid contextual sentiment analyzer with BERT/DistilBERT support and Sklearn fallback."""

    def __init__(self) -> None:
        self.pipeline: Optional[Pipeline] = None
        self.metrics: Dict[str, Any] = {}
        self.transformer_pipeline = None
        self.transformer_status: str = "not_initialized"
        self._vader = None

        self._init_vader()
        self._load_or_train_baseline()
        self._init_transformer()

    def _init_vader(self) -> None:
        try:
            from nltk.sentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()
        except Exception:
            self._vader = None

    def _init_transformer(self) -> None:
        if not ENABLE_TRANSFORMER:
            self.transformer_status = "disabled_by_config"
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            tokenizer = AutoTokenizer.from_pretrained(
                TRANSFORMER_MODEL_NAME,
                local_files_only=TRANSFORMER_LOCAL_ONLY,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                TRANSFORMER_MODEL_NAME,
                local_files_only=TRANSFORMER_LOCAL_ONLY,
            )
            self.transformer_pipeline = pipeline(
                "sentiment-analysis",
                model=model,
                tokenizer=tokenizer,
                truncation=True,
                max_length=256,
            )
            self.transformer_status = f"active:{TRANSFORMER_MODEL_NAME}"
        except Exception as exc:
            self.transformer_pipeline = None
            self.transformer_status = f"fallback_active ({type(exc).__name__})"
            logger.info(
                "Transformer model '%s' unavailable (%s). Using trained Scikit-learn fallback.",
                TRANSFORMER_MODEL_NAME,
                exc,
            )

    def train_and_evaluate(self, force: bool = False) -> Dict[str, Any]:
        """Train on train split, tune C on validation split, and evaluate on held-out test split."""
        if not force and MODEL_ARTIFACT_PATH.exists() and METRICS_ARTIFACT_PATH.exists():
            self.pipeline = joblib.load(MODEL_ARTIFACT_PATH)
            self.metrics = json.loads(METRICS_ARTIFACT_PATH.read_text(encoding="utf-8"))
            return self.metrics

        raw_samples = get_sentiment_dataset()
        seen = set()
        raw_texts: List[str] = []
        labels: List[str] = []
        for txt, lbl in raw_samples:
            norm = clean_text(txt, keep_punctuation=False)
            if norm and norm not in seen:
                seen.add(norm)
                raw_texts.append(txt)
                labels.append(lbl)

        feat_df = pd.DataFrame(_extract_vader_features(raw_texts, self._vader))
        y_arr = np.array(labels)
        idx = np.arange(len(feat_df))

        # Stratified 60% train / 20% validation / 20% test split
        idx_tv, idx_test = train_test_split(idx, test_size=0.20, random_state=42, stratify=y_arr)
        idx_train, idx_val = train_test_split(
            idx_tv, test_size=0.25, random_state=42, stratify=y_arr[idx_tv]
        )

        X_train, y_train = feat_df.iloc[idx_train], y_arr[idx_train]
        X_val, y_val = feat_df.iloc[idx_val], y_arr[idx_val]
        X_test, y_test = feat_df.iloc[idx_test], y_arr[idx_test]

        num_cols = ["vader_pos", "vader_neg", "vader_neu", "vader_compound", "has_contrast"]

        best_c = 1.0
        best_val_f1 = -1.0
        best_pipeline = None
        for c_val in [0.5, 1.0, 2.0, 4.0]:
            prep = ColumnTransformer(
                transformers=[
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1), "cleaned_text"),
                    ("lex", StandardScaler(), num_cols),
                ]
            )
            candidate = Pipeline([
                ("prep", prep),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=42)),
            ])
            candidate.fit(X_train, y_train)
            val_preds = candidate.predict(X_val)
            _, _, val_f1, _ = precision_recall_fscore_support(
                y_val, val_preds, average="macro", zero_division=0
            )
            if val_f1 > best_val_f1:
                best_val_f1 = float(val_f1)
                best_c = c_val
                best_pipeline = candidate

        assert best_pipeline is not None
        test_preds = best_pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, test_preds))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, test_preds, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_test, test_preds, labels=SENTIMENT_LABELS).tolist()

        self.pipeline = best_pipeline
        self.metrics = {
            "model_name": f"TF-IDF + VADER + LogisticRegression (C={best_c})",
            "task_type": "sentiment",
            "accuracy": round(acc, 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "validation_f1": round(best_val_f1, 4),
            "confusion_matrix": cm,
            "labels": SENTIMENT_LABELS,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "notes": (
                "Stratified 60/20/20 split on deduplicated domain dataset; "
                "TF-IDF + VADER lexical polarity features; C tuned on validation split; evaluated on held-out test split."
            ),
        }

        joblib.dump(self.pipeline, MODEL_ARTIFACT_PATH)
        METRICS_ARTIFACT_PATH.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
        return self.metrics

    def _load_or_train_baseline(self) -> None:
        self.train_and_evaluate(force=False)

    def predict(self, review_text: str) -> Dict[str, Any]:
        """Predict sentiment label (Positive, Negative, Neutral), confidence, and model metadata."""
        cleaned = clean_text(review_text, keep_punctuation=False)
        tokens = tokenize_text(review_text, remove_stopwords=True)

        if not cleaned:
            return {
                "review_text": review_text,
                "cleaned_text": "",
                "tokens": [],
                "sentiment_label": "Neutral",
                "confidence": 0.5,
                "probabilities": {"Negative": 0.25, "Neutral": 0.5, "Positive": 0.25},
                "model_used": "Rule-safe empty fallback",
                "is_fallback": True,
            }

        assert self.pipeline is not None
        row_df = pd.DataFrame(_extract_vader_features([review_text], self._vader))
        classes = list(self.pipeline.classes_)
        probs_raw = self.pipeline.predict_proba(row_df)[0]
        probs = {cls: float(p) for cls, p in zip(classes, probs_raw)}

        model_used = self.metrics.get("model_name", "TF-IDF + LogisticRegression") + " (Lightweight Fallback)"
        is_fallback = True

        # Use Transformer contextual score when loaded
        if self.transformer_pipeline is not None:
            try:
                t_res = self.transformer_pipeline(review_text)[0]
                t_label = str(t_res.get("label", "")).upper()
                t_score = float(t_res.get("score", 0.5))
                has_contrast = bool(re.search(r"\b(but|however|although|though|yet)\b", cleaned))

                if t_score < 0.72:
                    t_probs = {"Neutral": 0.62, "Positive": 0.19, "Negative": 0.19}
                elif "POS" in t_label:
                    t_probs = {
                        "Positive": t_score,
                        "Negative": (1.0 - t_score) * 0.5,
                        "Neutral": (1.0 - t_score) * 0.5,
                    }
                else:
                    t_probs = {
                        "Negative": t_score,
                        "Positive": (1.0 - t_score) * 0.5,
                        "Neutral": (1.0 - t_score) * 0.5,
                    }

                # When a review has explicit contrast (e.g. "camera is great, but battery drains"),
                # give balanced weight to the 3-class Sklearn model so Neutral/mixed reviews are respected
                w_trans = 0.45 if has_contrast else 0.60
                w_sk = 1.0 - w_trans
                probs = {
                    lbl: w_trans * t_probs.get(lbl, 0.0) + w_sk * probs.get(lbl, 0.0)
                    for lbl in SENTIMENT_LABELS
                }
                model_used = f"{TRANSFORMER_MODEL_NAME} + Sklearn Ensemble"
                is_fallback = False
            except Exception as exc:
                logger.warning("Transformer inference failed, using Sklearn baseline: %s", exc)

        total_p = sum(probs.values()) or 1.0
        probs = {lbl: round(probs.get(lbl, 0.0) / total_p, 4) for lbl in SENTIMENT_LABELS}
        best_label = max(SENTIMENT_LABELS, key=lambda lbl: probs[lbl])
        confidence = round(probs[best_label], 4)

        return {
            "review_text": review_text,
            "cleaned_text": cleaned,
            "tokens": tokens,
            "sentiment_label": best_label,
            "confidence": confidence,
            "probabilities": probs,
            "model_used": model_used,
            "is_fallback": is_fallback,
        }
