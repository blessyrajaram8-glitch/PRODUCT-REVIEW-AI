"""Pydantic schemas for request validation and API responses."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AspectSentimentItem(BaseModel):
    aspect: str
    sentiment: str
    confidence: float
    evidence_clause: str
    method: str


class SingleReviewInput(BaseModel):
    product_id: str = Field(default="CUSTOM-01", min_length=1, max_length=100)
    product_name: str = Field(default="Custom Product", min_length=1, max_length=255)
    category: str = Field(default="Electronics", max_length=120)
    review_text: str = Field(..., min_length=3)
    rating: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    review_date: Optional[str] = None
    reviewer_id: Optional[str] = None
    save_to_db: bool = True


class TextOnlyRequest(BaseModel):
    review_text: str = Field(..., min_length=2)
    rating: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    reviewer_id: Optional[str] = None
    review_date: Optional[str] = None
    product_id: Optional[str] = None


class BatchAnalyzeRequest(BaseModel):
    review_ids: Optional[List[int]] = None
    reanalyze: bool = False


class CompareProductsRequest(BaseModel):
    product_a_id: str = Field(..., min_length=1)
    product_b_id: str = Field(..., min_length=1)


class SentimentResponse(BaseModel):
    review_text: str
    cleaned_text: str
    tokens: List[str]
    sentiment_label: str
    confidence: float
    probabilities: Dict[str, float]
    model_used: str
    is_fallback: bool


class AspectAnalysisResponse(BaseModel):
    review_text: str
    cleaned_text: str
    aspects: List[AspectSentimentItem]
    total_aspects_detected: int
    model_used: str


class FakeReviewResponse(BaseModel):
    review_text: str
    prediction: str
    confidence: float
    suspicious_probability: float
    signals: List[str]
    features: Dict[str, Any]
    model_used: str


class FullReviewAnalysisResponse(BaseModel):
    review_id: Optional[int] = None
    product_id: str
    product_name: str
    category: str
    review_text: str
    cleaned_text: str
    tokens: List[str]
    rating: Optional[float]
    review_date: Optional[str]
    reviewer_id: Optional[str]
    is_duplicate: bool
    is_demo: bool
    sentiment_label: str
    sentiment_confidence: float
    sentiment_model_used: str
    aspects: List[AspectSentimentItem]
    fake_prediction: str
    fake_confidence: float
    fake_signals: List[str]
    fake_model_used: str
    explanation: str


class UploadResponse(BaseModel):
    dataset_id: int
    filename: str
    category: str
    total_rows: int
    valid_rows: int
    duplicate_rows: int
    missing_values_handled: int
    is_demo: bool
    preview: List[Dict[str, Any]]
    analyzed_count: int
