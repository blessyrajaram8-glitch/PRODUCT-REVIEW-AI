"""Fake / suspicious review detection pipeline using TF-IDF + behavioral metadata features."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import ARTIFACTS_DIR
from app.ml.datasets import get_fake_review_dataset
from app.ml.preprocessing import clean_text

FAKE_MODEL_PATH = ARTIFACTS_DIR / "fake_review_clf.joblib"
FAKE_METRICS_PATH = ARTIFACTS_DIR / "fake_review_metrics.json"

FAKE_LABELS = ["Likely genuine", "Potentially suspicious"]

NUMERIC_FEATURES = [
    "review_length",
    "word_count",
    "lexical_diversity",
    "exclamation_ratio",
    "caps_ratio",
    "duplicate_count",
    "max_text_similarity",
    "reviewer_activity_count",
    "rating_sentiment_mismatch",
    "hype_density",
]

HYPE_TERMS = {
    "amazing", "awesome", "best", "buy", "five", "stars", "super", "must",
    "recommended", "100", "genuine", "immediately", "offer", "deal", "universe",
    "guaranteed", "seller", "incredible", "wonderful", "perfect",
}


def compute_text_behavioral_features(
    review_text: str,
    rating: Optional[float] = None,
    sentiment_probs: Optional[Dict[str, float]] = None,
    duplicate_count: int = 1,
    max_text_similarity: float = 0.15,
    reviewer_activity_count: int = 1,
) -> Dict[str, float]:
    """Compute engineered linguistic and metadata features for fake review detection."""
    raw = str(review_text or "")
    cleaned = clean_text(raw, keep_punctuation=False)
    words = cleaned.split()
    word_count = len(words)
    unique_words = len(set(words))
    lexical_diversity = (unique_words / word_count) if word_count > 0 else 0.0

    exclamations = raw.count("!")
    exclamation_ratio = exclamations / max(len(raw), 1)
    upper_chars = sum(1 for ch in raw if ch.isupper())
    caps_ratio = upper_chars / max(len(raw), 1)

    hype_hits = sum(1 for w in words if w in HYPE_TERMS)
    hype_density = hype_hits / max(word_count, 1)

    # Compute mismatch between star rating [1..5] and text sentiment polarity [0..1]
    rating_sentiment_mismatch = 0.0
    if rating is not None and sentiment_probs is not None:
        norm_rating = (float(rating) - 1.0) / 4.0  # 1->0.0, 3->0.5, 5->1.0
        pos_p = sentiment_probs.get("Positive", 0.33)
        neg_p = sentiment_probs.get("Negative", 0.33)
        neu_p = sentiment_probs.get("Neutral", 0.34)
        text_polarity = pos_p * 1.0 + neu_p * 0.5 + neg_p * 0.0
        rating_sentiment_mismatch = abs(norm_rating - text_polarity)

    return {
        "review_length": float(len(raw)),
        "word_count": float(word_count),
        "lexical_diversity": round(float(lexical_diversity), 4),
        "exclamation_ratio": round(float(exclamation_ratio), 4),
        "caps_ratio": round(float(caps_ratio), 4),
        "duplicate_count": float(max(duplicate_count, 1)),
        "max_text_similarity": round(float(max_text_similarity), 4),
        "reviewer_activity_count": float(max(reviewer_activity_count, 1)),
        "rating_sentiment_mismatch": round(float(rating_sentiment_mismatch), 4),
        "hype_density": round(float(hype_density), 4),
    }


class FakeReviewDetector:
    """Scikit-learn classifier combining TF-IDF n-grams with behavioral metadata features."""

    def __init__(self) -> None:
        self.pipeline: Optional[Pipeline] = None
        self.metrics: Dict[str, Any] = {}
        self.comparison_metrics: List[Dict[str, Any]] = []
        self.train_and_evaluate(force=False)

    def _build_dataframe(self, rows: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, np.ndarray]:
        records = []
        labels = []
        for r in rows:
            feats = compute_text_behavioral_features(
                review_text=r["text"],
                rating=r.get("rating"),
                duplicate_count=r.get("duplicate_count", 1),
                max_text_similarity=r.get("max_text_similarity", 0.15),
                reviewer_activity_count=r.get("reviewer_activity_count", 1),
            )
            # Use dataset's precomputed mismatch if sentiment_probs weren't passed
            feats["rating_sentiment_mismatch"] = float(r.get("rating_sentiment_mismatch", 0.05))
            feats["cleaned_text"] = clean_text(r["text"], keep_punctuation=False)
            records.append(feats)
            labels.append(int(r["label"]))
        return pd.DataFrame(records), np.array(labels)

    def train_and_evaluate(self, force: bool = False) -> Dict[str, Any]:
        """Train Logistic Regression & Random Forest on train split, select on validation, evaluate on test."""
        if not force and FAKE_MODEL_PATH.exists() and FAKE_METRICS_PATH.exists():
            self.pipeline = joblib.load(FAKE_MODEL_PATH)
            saved = json.loads(FAKE_METRICS_PATH.read_text(encoding="utf-8"))
            self.metrics = saved["selected_model"]
            self.comparison_metrics = saved.get("all_candidates", [])
            return self.metrics

        raw_rows = get_fake_review_dataset()
        seen = set()
        dedup_rows = []
        for row in raw_rows:
            norm = clean_text(row["text"], keep_punctuation=False)
            if norm and norm not in seen:
                seen.add(norm)
                dedup_rows.append(row)

        df_all, y_all = self._build_dataframe(dedup_rows)
        idx = np.arange(len(df_all))

        idx_tv, idx_test = train_test_split(
            idx, test_size=0.20, random_state=42, stratify=y_all
        )
        idx_train, idx_val = train_test_split(
            idx_tv, test_size=0.25, random_state=42, stratify=y_all[idx_tv]
        )

        X_train, y_train = df_all.iloc[idx_train], y_all[idx_train]
        X_val, y_val = df_all.iloc[idx_val], y_all[idx_val]
        X_test, y_test = df_all.iloc[idx_test], y_all[idx_test]

        def make_preprocessor():
            return ColumnTransformer(
                transformers=[
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1000, sublinear_tf=True), "cleaned_text"),
                    ("num", StandardScaler(), NUMERIC_FEATURES),
                ]
            )

        candidates = [
            (
                "Logistic Regression (TF-IDF + Metadata)",
                Pipeline([
                    ("prep", make_preprocessor()),
                    ("clf", LogisticRegression(C=1.5, max_iter=1000, random_state=42)),
                ]),
            ),
            (
                "Random Forest (TF-IDF + Metadata)",
                Pipeline([
                    ("prep", make_preprocessor()),
                    ("clf", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)),
                ]),
            ),
        ]

        best_val_f1 = -1.0
        best_name = ""
        best_pipe = None
        all_candidate_results: List[Dict[str, Any]] = []

        for name, pipe in candidates:
            pipe.fit(X_train, y_train)
            val_preds = pipe.predict(X_val)
            _, _, val_f1, _ = precision_recall_fscore_support(y_val, val_preds, average="macro", zero_division=0)

            test_preds = pipe.predict(X_test)
            acc = float(accuracy_score(y_test, test_preds))
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, test_preds, average="macro", zero_division=0)
            cm = confusion_matrix(y_test, test_preds, labels=[0, 1]).tolist()

            entry = {
                "model_name": name,
                "task_type": "fake_review",
                "accuracy": round(acc, 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "validation_f1": round(float(val_f1), 4),
                "confusion_matrix": cm,
                "labels": FAKE_LABELS,
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
                "notes": (
                    "Combines TF-IDF text features with behavioral metadata "
                    "(length, lexical diversity, duplicates, text similarity, reviewer burst activity, rating-sentiment mismatch)."
                ),
            }
            all_candidate_results.append(entry)

            if val_f1 > best_val_f1:
                best_val_f1 = float(val_f1)
                best_name = name
                best_pipe = pipe

        assert best_pipe is not None
        self.pipeline = best_pipe
        self.comparison_metrics = all_candidate_results
        self.metrics = next(m for m in all_candidate_results if m["model_name"] == best_name)

        joblib.dump(self.pipeline, FAKE_MODEL_PATH)
        FAKE_METRICS_PATH.write_text(
            json.dumps({"selected_model": self.metrics, "all_candidates": all_candidate_results}, indent=2),
            encoding="utf-8",
        )
        return self.metrics

    def compute_batch_similarity_and_activity(
        self,
        reviews: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Compute pairwise TF-IDF cosine similarity, duplicate counts, and reviewer burst counts across a batch."""
        if not reviews:
            return []

        cleaned_list = [clean_text(r.get("review_text", ""), keep_punctuation=False) for r in reviews]
        # Duplicate counts
        dup_counts: Dict[str, int] = {}
        for c in cleaned_list:
            dup_counts[c] = dup_counts.get(c, 0) + 1

        # Reviewer activity counts
        reviewer_counts: Dict[str, int] = {}
        for r in reviews:
            rid = str(r.get("reviewer_id") or "").strip()
            if rid:
                reviewer_counts[rid] = reviewer_counts.get(rid, 0) + 1

        # Pairwise TF-IDF similarity
        max_sims = [0.15] * len(reviews)
        if len(reviews) > 1 and any(cleaned_list):
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
                mat = vec.fit_transform(cleaned_list)
                sim_mat = cosine_similarity(mat)
                np.fill_diagonal(sim_mat, 0.0)
                max_sims = [float(np.max(sim_mat[i])) for i in range(len(reviews))]
            except Exception:
                pass

        enriched = []
        for idx, r in enumerate(reviews):
            c = cleaned_list[idx]
            rid = str(r.get("reviewer_id") or "").strip()
            enriched.append({
                "duplicate_count": dup_counts.get(c, 1),
                "max_text_similarity": round(max_sims[idx], 4),
                "reviewer_activity_count": reviewer_counts.get(rid, 1) if rid else 1,
            })
        return enriched

    def predict(
        self,
        review_text: str,
        rating: Optional[float] = None,
        sentiment_probs: Optional[Dict[str, float]] = None,
        duplicate_count: int = 1,
        max_text_similarity: float = 0.15,
        reviewer_activity_count: int = 1,
    ) -> Dict[str, Any]:
        """Predict Likely genuine vs Potentially suspicious with confidence and interpretable signals."""
        assert self.pipeline is not None

        feats = compute_text_behavioral_features(
            review_text=review_text,
            rating=rating,
            sentiment_probs=sentiment_probs,
            duplicate_count=duplicate_count,
            max_text_similarity=max_text_similarity,
            reviewer_activity_count=reviewer_activity_count,
        )
        cleaned = clean_text(review_text, keep_punctuation=False)
        row_df = pd.DataFrame([{**feats, "cleaned_text": cleaned}])

        probs = self.pipeline.predict_proba(row_df)[0]
        suspicious_prob = float(probs[1])

        # Build human-readable heuristic + ML evidence signals
        signals: List[str] = []
        if feats["rating_sentiment_mismatch"] >= 0.72:
            signals.append(
                f"Rating ({rating} stars) strongly contradicts the text sentiment polarity "
                f"(mismatch={feats['rating_sentiment_mismatch']:.2f})."
            )
        if feats["duplicate_count"] >= 2:
            signals.append(f"Repeated/duplicate review text detected ({int(feats['duplicate_count'])} occurrences).")
        if feats["max_text_similarity"] >= 0.80:
            signals.append(f"High text similarity ({feats['max_text_similarity']:.2f}) with another review in dataset.")
        if feats["reviewer_activity_count"] >= 3:
            signals.append(f"High reviewer burst activity ({int(feats['reviewer_activity_count'])} reviews from same Reviewer ID).")
        if feats["hype_density"] >= 0.30 and feats["word_count"] <= 16:
            signals.append("High concentration of generic promotional hype phrases in a short review.")
        if feats["exclamation_ratio"] >= 0.04:
            signals.append("Excessive exclamation punctuation typical of promotional spam.")

        # Blend clear structural anomaly override only when strong multi-signal evidence exists
        if feats["rating_sentiment_mismatch"] >= 0.75:
            suspicious_prob = max(suspicious_prob, 0.82)
        if feats["duplicate_count"] >= 2 and feats["max_text_similarity"] >= 0.85:
            suspicious_prob = max(suspicious_prob, 0.85)
        if not signals and feats["rating_sentiment_mismatch"] < 0.50:
            suspicious_prob = min(suspicious_prob, 0.35)

        suspicious_prob = round(min(max(suspicious_prob, 0.01), 0.99), 4)
        is_suspicious = suspicious_prob >= 0.50
        prediction = "Potentially suspicious" if is_suspicious else "Likely genuine"
        confidence = suspicious_prob if is_suspicious else round(1.0 - suspicious_prob, 4)

        if not signals:
            signals.append(
                "No strong duplicate, promotional spam, or rating-sentiment contradiction signals detected."
            )

        return {
            "review_text": review_text,
            "prediction": prediction,
            "confidence": confidence,
            "suspicious_probability": suspicious_prob,
            "signals": signals,
            "features": feats,
            "model_used": self.metrics.get("model_name", "Sklearn Fake Review Classifier"),
        }
