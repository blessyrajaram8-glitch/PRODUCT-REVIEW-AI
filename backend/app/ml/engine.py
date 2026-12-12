"""Unified ML Engine coordinating Sentiment, Aspect-Based Sentiment, and Fake Review pipelines."""

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.ml.absa_model import AspectBasedSentimentAnalyzer
from app.ml.fake_review_model import FakeReviewDetector
from app.ml.sentiment_model import SentimentAnalyzer
from app.models.entities import ModelMetric


class MLEngine:
    """Singleton container for all trained NLP & ML models."""

    def __init__(self) -> None:
        self.sentiment = SentimentAnalyzer()
        self.absa = AspectBasedSentimentAnalyzer(sentiment_analyzer=self.sentiment)
        self.fake_detector = FakeReviewDetector()

    def build_explanation(
        self,
        sentiment_res: Dict[str, Any],
        absa_res: Dict[str, Any],
        fake_res: Dict[str, Any],
    ) -> str:
        """Generate a concise human-readable explanation for every analyzed review."""
        sent_label = sentiment_res["sentiment_label"]
        sent_conf = int(round(sentiment_res["confidence"] * 100))
        aspects = absa_res.get("aspects", [])

        if aspects:
            aspect_summary = ", ".join(f"{a['aspect']} ({a['sentiment']})" for a in aspects)
            aspect_part = f"Detected {len(aspects)} aspect(s): {aspect_summary}."
        else:
            aspect_part = "No specific product aspect clause was explicitly identified."

        fake_label = fake_res["prediction"]
        fake_conf = int(round(fake_res["confidence"] * 100))
        primary_signal = fake_res["signals"][0] if fake_res.get("signals") else ""

        return (
            f"Overall sentiment is {sent_label} ({sent_conf}% confidence via {sentiment_res['model_used']}). "
            f"{aspect_part} "
            f"Authenticity assessment: {fake_label} ({fake_conf}% confidence). {primary_signal}"
        )

    def analyze_complete(
        self,
        review_text: str,
        rating: Optional[float] = None,
        duplicate_count: int = 1,
        max_text_similarity: float = 0.15,
        reviewer_activity_count: int = 1,
    ) -> Dict[str, Any]:
        """Run full Sentiment + ABSA + Fake Review detection + Explanation."""
        sent_res = self.sentiment.predict(review_text)
        absa_res = self.absa.analyze(review_text)
        fake_res = self.fake_detector.predict(
            review_text=review_text,
            rating=rating,
            sentiment_probs=sent_res["probabilities"],
            duplicate_count=duplicate_count,
            max_text_similarity=max_text_similarity,
            reviewer_activity_count=reviewer_activity_count,
        )
        explanation = self.build_explanation(sent_res, absa_res, fake_res)
        return {
            "sentiment": sent_res,
            "absa": absa_res,
            "fake": fake_res,
            "explanation": explanation,
        }

    def get_metrics_summary(self) -> List[Dict[str, Any]]:
        """Return evaluated test-set metrics for all models."""
        metrics = [
            self.sentiment.metrics,
            self.absa.metrics,
            self.absa.sentiment_metrics,
        ]
        metrics.extend(self.fake_detector.comparison_metrics or [self.fake_detector.metrics])
        return metrics

    def persist_metrics_to_db(self, db: Session) -> None:
        """Persist evaluated model metrics into SQLite model_metrics table."""
        db.query(ModelMetric).delete()
        for m in self.get_metrics_summary():
            row = ModelMetric(
                model_name=m["model_name"],
                task_type=m["task_type"],
                accuracy=float(m["accuracy"]),
                precision=float(m["precision"]),
                recall=float(m["recall"]),
                f1_score=float(m["f1_score"]),
                confusion_matrix_json=json.dumps(m.get("confusion_matrix", [])),
                labels_json=json.dumps(m.get("labels", [])),
                train_size=int(m.get("train_size", 0)),
                val_size=int(m.get("val_size", 0)),
                test_size=int(m.get("test_size", 0)),
                notes=str(m.get("notes", "")),
            )
            db.add(row)
        db.commit()


@lru_cache(maxsize=1)
def get_ml_engine() -> MLEngine:
    return MLEngine()
