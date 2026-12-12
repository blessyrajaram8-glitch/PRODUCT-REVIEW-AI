"""SQLAlchemy ORM entities for datasets, products, reviews, analyses, and model metrics."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database.db import Base


def utc_now():
    return datetime.now(timezone.utc)


class DatasetUpload(Base):
    __tablename__ = "dataset_uploads"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    category = Column(String(120), default="General")
    total_rows = Column(Integer, default=0)
    valid_rows = Column(Integer, default=0)
    duplicate_rows = Column(Integer, default=0)
    is_demo = Column(Boolean, default=False)
    uploaded_at = Column(DateTime, default=utc_now)

    reviews = relationship("Review", back_populates="dataset", cascade="all, delete-orphan")


class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    product_id = Column(String(100), unique=True, nullable=False, index=True)
    product_name = Column(String(255), nullable=False)
    category = Column(String(120), default="General", index=True)
    created_at = Column(DateTime, default=utc_now)

    reviews = relationship("Review", back_populates="product", cascade="all, delete-orphan")


class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("dataset_uploads.id"), nullable=True, index=True)
    product_id = Column(String(100), ForeignKey("products.product_id"), nullable=False, index=True)
    product_name = Column(String(255), nullable=False)
    category = Column(String(120), default="General", index=True)
    review_text = Column(Text, nullable=False)
    cleaned_text = Column(Text, nullable=False)
    tokens_json = Column(Text, default="[]")
    rating = Column(Float, nullable=True)
    review_date = Column(String(64), nullable=True)
    reviewer_id = Column(String(120), nullable=True, index=True)
    is_duplicate = Column(Boolean, default=False)
    is_demo = Column(Boolean, default=False)
    created_at = Column(DateTime, default=utc_now)

    dataset = relationship("DatasetUpload", back_populates="reviews")
    product = relationship("Product", back_populates="reviews")
    analysis = relationship("AnalysisResult", back_populates="review", uselist=False, cascade="all, delete-orphan")


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    review_id = Column(Integer, ForeignKey("reviews.id"), unique=True, nullable=False, index=True)
    sentiment_label = Column(String(32), nullable=False, index=True)
    sentiment_confidence = Column(Float, nullable=False)
    sentiment_model_used = Column(String(128), nullable=False)
    aspects_json = Column(Text, default="[]")
    fake_prediction = Column(String(64), nullable=False, index=True)
    fake_confidence = Column(Float, nullable=False)
    fake_signals_json = Column(Text, default="[]")
    fake_model_used = Column(String(128), nullable=False)
    explanation = Column(Text, nullable=False)
    analyzed_at = Column(DateTime, default=utc_now)

    review = relationship("Review", back_populates="analysis")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(128), nullable=False)
    task_type = Column(String(64), nullable=False, index=True)
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    confusion_matrix_json = Column(Text, default="[]")
    labels_json = Column(Text, default="[]")
    train_size = Column(Integer, default=0)
    val_size = Column(Integer, default=0)
    test_size = Column(Integer, default=0)
    notes = Column(Text, default="")
    evaluated_at = Column(DateTime, default=utc_now)
