"""Aspect-Based Sentiment Analysis (ABSA) using discourse clause splitting, ML multi-aspect classification, and semantic prototype similarity."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.config import ARTIFACTS_DIR
from app.ml.datasets import ASPECT_CATEGORIES, get_aspect_dataset
from app.ml.preprocessing import clean_text, split_into_clauses
from app.ml.sentiment_model import SENTIMENT_LABELS, SentimentAnalyzer

ASPECT_MODEL_PATH = ARTIFACTS_DIR / "aspect_classifier.joblib"
ASPECT_SENTIMENT_PATH = ARTIFACTS_DIR / "aspect_sentiment_clf.joblib"
ASPECT_METRICS_PATH = ARTIFACTS_DIR / "aspect_metrics.json"

# Semantic prototype descriptions for zero-shot / low-overlap generalization
ASPECT_PROTOTYPES: Dict[str, str] = {
    "Camera": "camera lens photo photography video portrait selfie autofocus low light zoom shutter night mode megapixels webcam",
    "Battery": "battery charging charger endurance power drain backup standby mAh runtime fast charge hours life",
    "Display": "display screen oled amoled brightness resolution refresh rate 120hz 60hz pixels color glare touchscreen panel bezel",
    "Price": "price cost value money expensive overpriced affordable budget discount deal worth penny tag refund fee",
    "Performance": "performance speed processor cpu ram lag freeze crash stutter multitasking gaming thermal fan boot responsiveness",
    "Product Quality": "build quality material plastic aluminum glass hinge durable craftsmanship finish sturdy flimsy scratch sound audio speakers",
    "Delivery": "delivery shipping courier package parcel box arrived delayed dispatch tracking transit damaged sealed",
    "Customer Service": "customer service support warranty replacement refund representative agent chat email hotline ticket helpdesk",
}

POSITIVE_CUES = {
    "amazing", "excellent", "fantastic", "great", "love", "phenomenal",
    "reliable", "smooth", "wonderful",
}
NEGATIVE_CUES = {
    "awful", "bad", "broken", "crashes", "defective", "disappointing",
    "drain", "drains", "draining", "fails", "horrible", "lag", "laggy",
    "poor", "terrible", "unusable",
}


class AspectBasedSentimentAnalyzer:
    """Extracts multiple product aspects from review clauses and predicts independent per-aspect sentiment."""

    def __init__(self, sentiment_analyzer: Optional[SentimentAnalyzer] = None) -> None:
        self.sentiment_analyzer = sentiment_analyzer
        self.aspect_clf: Optional[Pipeline] = None
        self.aspect_sentiment_clf: Optional[Pipeline] = None
        self.proto_vectorizer: Optional[TfidfVectorizer] = None
        self.proto_matrix = None
        self.metrics: Dict[str, Any] = {}
        self.sentiment_metrics: Dict[str, Any] = {}
        self._init_prototypes()
        self.train_and_evaluate(force=False)

    def _init_prototypes(self) -> None:
        self.proto_vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        proto_texts = [ASPECT_PROTOTYPES[asp] for asp in ASPECT_CATEGORIES]
        self.proto_matrix = self.proto_vectorizer.fit_transform(proto_texts)

    def train_and_evaluate(self, force: bool = False) -> Dict[str, Any]:
        """Train aspect identification and aspect-sentiment models on 60/20/20 deduplicated splits."""
        if (
            not force
            and ASPECT_MODEL_PATH.exists()
            and ASPECT_SENTIMENT_PATH.exists()
            and ASPECT_METRICS_PATH.exists()
        ):
            self.aspect_clf = joblib.load(ASPECT_MODEL_PATH)
            self.aspect_sentiment_clf = joblib.load(ASPECT_SENTIMENT_PATH)
            saved = json.loads(ASPECT_METRICS_PATH.read_text(encoding="utf-8"))
            self.metrics = saved["aspect_detection"]
            self.sentiment_metrics = saved["aspect_sentiment"]
            return saved

        raw = get_aspect_dataset()
        seen = set()
        clauses: List[str] = []
        aspects: List[str] = []
        sentiments: List[str] = []

        for clause, asp, sent in raw:
            norm = clean_text(clause, keep_punctuation=False)
            if norm and norm not in seen:
                seen.add(norm)
                clauses.append(norm)
                aspects.append(asp)
                sentiments.append(sent)

        # Split stratified by aspect category to preserve balance across all 8 aspects
        idx = list(range(len(clauses)))
        idx_train_val, idx_test = train_test_split(
            idx, test_size=0.20, random_state=42, stratify=aspects
        )
        aspects_tv = [aspects[i] for i in idx_train_val]
        idx_train, idx_val = train_test_split(
            idx_train_val, test_size=0.25, random_state=42, stratify=aspects_tv
        )

        X_train = [clauses[i] for i in idx_train]
        X_val = [clauses[i] for i in idx_val]
        X_test = [clauses[i] for i in idx_test]

        y_asp_train = [aspects[i] for i in idx_train]
        y_asp_val = [aspects[i] for i in idx_val]
        y_asp_test = [aspects[i] for i in idx_test]

        y_sent_train = [sentiments[i] for i in idx_train]
        y_sent_val = [sentiments[i] for i in idx_val]
        y_sent_test = [sentiments[i] for i in idx_test]

        # 1. Aspect detection classifier tuned on validation set
        best_asp_c = 2.0
        best_asp_f1 = -1.0
        best_asp_clf = None
        for c_val in [1.0, 2.0, 4.0, 6.0]:
            cand = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=42)),
            ])
            cand.fit(X_train, y_asp_train)
            vp = cand.predict(X_val)
            _, _, vf1, _ = precision_recall_fscore_support(y_asp_val, vp, average="macro", zero_division=0)
            if vf1 > best_asp_f1:
                best_asp_f1 = float(vf1)
                best_asp_c = c_val
                best_asp_clf = cand

        assert best_asp_clf is not None
        asp_test_preds = best_asp_clf.predict(X_test)
        asp_acc = float(accuracy_score(y_asp_test, asp_test_preds))
        asp_p, asp_r, asp_f1, _ = precision_recall_fscore_support(
            y_asp_test, asp_test_preds, average="macro", zero_division=0
        )
        asp_cm = confusion_matrix(y_asp_test, asp_test_preds, labels=ASPECT_CATEGORIES).tolist()

        # 2. Aspect-level clause sentiment classifier tuned on validation set
        best_s_c = 2.0
        best_s_f1 = -1.0
        best_s_clf = None
        for c_val in [0.5, 1.0, 2.0, 4.0]:
            cand = Pipeline([
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=42)),
            ])
            cand.fit(X_train, y_sent_train)
            vp = cand.predict(X_val)
            _, _, vf1, _ = precision_recall_fscore_support(y_sent_val, vp, average="macro", zero_division=0)
            if vf1 > best_s_f1:
                best_s_f1 = float(vf1)
                best_s_c = c_val
                best_s_clf = cand

        assert best_s_clf is not None
        s_test_preds = best_s_clf.predict(X_test)
        s_acc = float(accuracy_score(y_sent_test, s_test_preds))
        s_p, s_r, s_f1, _ = precision_recall_fscore_support(
            y_sent_test, s_test_preds, average="macro", zero_division=0
        )
        s_cm = confusion_matrix(y_sent_test, s_test_preds, labels=SENTIMENT_LABELS).tolist()

        self.aspect_clf = best_asp_clf
        self.aspect_sentiment_clf = best_s_clf

        self.metrics = {
            "model_name": f"NLP Clause Splitter + TF-IDF LogisticRegression (C={best_asp_c})",
            "task_type": "absa_aspect_detection",
            "accuracy": round(asp_acc, 4),
            "precision": round(float(asp_p), 4),
            "recall": round(float(asp_r), 4),
            "f1_score": round(float(asp_f1), 4),
            "validation_f1": round(best_asp_f1, 4),
            "confusion_matrix": asp_cm,
            "labels": ASPECT_CATEGORIES,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "notes": "Evaluated on held-out aspect clauses across 8 product aspect categories.",
        }

        self.sentiment_metrics = {
            "model_name": f"Clause-Level TF-IDF LogisticRegression (C={best_s_c})",
            "task_type": "absa_aspect_sentiment",
            "accuracy": round(s_acc, 4),
            "precision": round(float(s_p), 4),
            "recall": round(float(s_r), 4),
            "f1_score": round(float(s_f1), 4),
            "validation_f1": round(best_s_f1, 4),
            "confusion_matrix": s_cm,
            "labels": SENTIMENT_LABELS,
            "train_size": len(X_train),
            "val_size": len(X_val),
            "test_size": len(X_test),
            "notes": "Evaluated on held-out aspect clauses for Positive/Negative/Neutral sentiment.",
        }

        saved = {
            "aspect_detection": self.metrics,
            "aspect_sentiment": self.sentiment_metrics,
        }
        joblib.dump(self.aspect_clf, ASPECT_MODEL_PATH)
        joblib.dump(self.aspect_sentiment_clf, ASPECT_SENTIMENT_PATH)
        ASPECT_METRICS_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        return saved

    def _detect_aspects_in_clause(self, clause_clean: str) -> List[Tuple[str, float, str]]:
        """Detect one or more aspects in a single clause using ML classifier + semantic prototype similarity."""
        assert self.aspect_clf is not None and self.proto_vectorizer is not None

        clf_classes = list(self.aspect_clf.classes_)
        clf_probs = self.aspect_clf.predict_proba([clause_clean])[0]
        prob_map = {c: float(p) for c, p in zip(clf_classes, clf_probs)}

        # Semantic cosine similarity against domain aspect prototypes
        clause_vec = self.proto_vectorizer.transform([clause_clean])
        sims = cosine_similarity(clause_vec, self.proto_matrix)[0]
        sim_map = {asp: float(s) for asp, s in zip(ASPECT_CATEGORIES, sims)}

        detected: List[Tuple[str, float, str]] = []
        # Combine ML probability + semantic prototype similarity
        combined_scores: Dict[str, float] = {}
        for asp in ASPECT_CATEGORIES:
            combined_scores[asp] = 0.65 * prob_map.get(asp, 0.0) + 0.35 * min(sim_map.get(asp, 0.0) * 2.2, 1.0)

        # Sort descending
        ranked = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        top_asp, top_score = ranked[0]

        # Accept primary aspect if meaningful signal exists
        if top_score >= 0.24 or sim_map.get(top_asp, 0.0) >= 0.12:
            method = "ML Classifier + Semantic Similarity"
            detected.append((top_asp, round(min(max(top_score, 0.45), 0.99), 4), method))

        # Check secondary aspect inside same clause (e.g., "crisp screen and fast processor")
        for asp, score in ranked[1:3]:
            if sim_map.get(asp, 0.0) >= 0.16 and score >= 0.23:
                detected.append((asp, round(min(max(score, 0.42), 0.96), 4), "Multi-Aspect Clause Extraction"))

        return detected

    def _predict_clause_sentiment(self, clause_raw: str, clause_clean: str) -> Tuple[str, float]:
        """Predict sentiment independently for a single aspect clause."""
        assert self.aspect_sentiment_clf is not None
        classes = list(self.aspect_sentiment_clf.classes_)
        probs_a = self.aspect_sentiment_clf.predict_proba([clause_clean])[0]
        prob_map = {c: float(p) for c, p in zip(classes, probs_a)}

        if self.sentiment_analyzer is not None:
            overall_pred = self.sentiment_analyzer.predict(clause_raw)
            overall_probs = overall_pred["probabilities"]
            for lbl in SENTIMENT_LABELS:
                prob_map[lbl] = 0.55 * prob_map.get(lbl, 0.0) + 0.45 * overall_probs.get(lbl, 0.0)

        # Preserve strong clause-level wording when the learned models are uncertain.
        words = set(clause_clean.split())
        positive_evidence = bool(words & POSITIVE_CUES)
        negative_evidence = bool(words & NEGATIVE_CUES)
        ranked_probs = sorted(prob_map.values(), reverse=True)
        if positive_evidence != negative_evidence and ranked_probs[0] - ranked_probs[1] < 0.15:
            cue_label = "Positive" if positive_evidence else "Negative"
            prob_map[cue_label] = max(prob_map.get(cue_label, 0.0), 0.65)

        # Negation safety check for short negated clauses (e.g., "camera is not good")
        if re.search(r"\b(not|never|hardly|barely|no)\s+(good|great|fast|sharp|bright|worth|reliable|happy)\b", clause_clean):
            prob_map["Negative"] = max(prob_map.get("Negative", 0.0), 0.72)

        total = sum(prob_map.values()) or 1.0
        norm = {k: v / total for k, v in prob_map.items()}
        best_lbl = max(SENTIMENT_LABELS, key=lambda l: norm[l])
        return best_lbl, round(norm[best_lbl], 4)

    def analyze(self, review_text: str) -> Dict[str, Any]:
        """Analyze a full review for all mentioned product aspects and their independent sentiments."""
        cleaned_full = clean_text(review_text, keep_punctuation=False)
        clauses = split_into_clauses(review_text)

        aspect_records: Dict[str, List[Dict[str, Any]]] = {}
        for clause in clauses:
            clause_clean = clean_text(clause, keep_punctuation=False)
            if not clause_clean:
                continue
            detected_aspects = self._detect_aspects_in_clause(clause_clean)
            if not detected_aspects:
                continue

            clause_sent, sent_conf = self._predict_clause_sentiment(clause, clause_clean)
            for asp, asp_conf, method in detected_aspects:
                combined_conf = round(0.5 * asp_conf + 0.5 * sent_conf, 4)
                aspect_records.setdefault(asp, []).append({
                    "aspect": asp,
                    "sentiment": clause_sent,
                    "confidence": combined_conf,
                    "evidence_clause": clause,
                    "method": method,
                })

        # Aggregate multiple clauses mentioning the same aspect
        final_aspects: List[Dict[str, Any]] = []
        for asp in ASPECT_CATEGORIES:
            entries = aspect_records.get(asp)
            if not entries:
                continue
            if len(entries) == 1:
                final_aspects.append(entries[0])
            else:
                best = max(entries, key=lambda e: e["confidence"])
                clauses_joined = " | ".join(e["evidence_clause"] for e in entries)
                final_aspects.append({
                    "aspect": asp,
                    "sentiment": best["sentiment"],
                    "confidence": round(sum(e["confidence"] for e in entries) / len(entries), 4),
                    "evidence_clause": clauses_joined,
                    "method": best["method"],
                })

        return {
            "review_text": review_text,
            "cleaned_text": cleaned_full,
            "aspects": final_aspects,
            "total_aspects_detected": len(final_aspects),
            "model_used": self.metrics.get("model_name", "ABSA NLP Pipeline"),
        }
