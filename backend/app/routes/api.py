"""FastAPI REST API routes for review upload, NLP/ML analysis, dashboard, comparison, and reports."""

import io
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.ml.engine import get_ml_engine
from app.models.entities import DatasetUpload, Product, Review
from app.schemas.review_schemas import (
    AspectAnalysisResponse,
    CompareProductsRequest,
    FakeReviewResponse,
    SentimentResponse,
    SingleReviewInput,
    TextOnlyRequest,
)
from app.services.report_service import generate_csv_report, generate_pdf_report
from app.services.review_service import (
    analyze_review_records,
    compare_two_products,
    create_and_analyze_single_review,
    get_dashboard_summary,
    ingest_dataframe,
    list_products,
    list_reviews,
    seed_demo_data_if_empty,
)

router = APIRouter(prefix="/api", tags=["Review Analysis API"])


@router.get("/health")
def health_check():
    engine = get_ml_engine()
    return {
        "status": "ok",
        "transformer_status": engine.sentiment.transformer_status,
    }


@router.get("/metrics")
def get_model_metrics():
    engine = get_ml_engine()
    return {
        "transformer_status": engine.sentiment.transformer_status,
        "models": engine.get_metrics_summary(),
    }


@router.post("/retrain")
def retrain_models(db: Session = Depends(get_db)):
    engine = get_ml_engine()
    engine.sentiment.train_and_evaluate(force=True)
    engine.absa.train_and_evaluate(force=True)
    engine.fake_detector.train_and_evaluate(force=True)
    engine.persist_metrics_to_db(db)
    return {
        "message": "All models retrained and evaluated on held-out test splits.",
        "models": engine.get_metrics_summary(),
    }


@router.post("/upload")
async def upload_reviews_csv(
    file: UploadFile = File(...),
    category: str = Form("General"),
    auto_analyze: bool = Form(True),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {exc}")

    try:
        result = ingest_dataframe(
            db=db,
            df=df,
            filename=file.filename,
            default_category=category.strip() or "General",
            is_demo=False,
            auto_analyze=auto_analyze,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload processing failed: {exc}")

    return result


@router.post("/analyze")
def analyze_reviews(
    payload: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db),
):
    """Analyze either a single submitted review (with review_text) or a batch of stored reviews."""
    if "review_text" in payload:
        try:
            req = SingleReviewInput(**payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc))

        return create_and_analyze_single_review(
            db=db,
            product_id=req.product_id,
            product_name=req.product_name,
            category=req.category,
            review_text=req.review_text,
            rating=req.rating,
            review_date=req.review_date,
            reviewer_id=req.reviewer_id,
            save_to_db=req.save_to_db,
        )

    review_ids = payload.get("review_ids")
    reanalyze = bool(payload.get("reanalyze", False))
    count = analyze_review_records(db=db, review_ids=review_ids, reanalyze=reanalyze)
    return {"analyzed_count": count, "message": f"Analyzed {count} review(s)."}


@router.post("/sentiment", response_model=SentimentResponse)
def analyze_sentiment(req: TextOnlyRequest):
    engine = get_ml_engine()
    return engine.sentiment.predict(req.review_text)


@router.post("/aspect-analysis", response_model=AspectAnalysisResponse)
def analyze_aspects(req: TextOnlyRequest):
    engine = get_ml_engine()
    return engine.absa.analyze(req.review_text)


@router.post("/fake-review-detection", response_model=FakeReviewResponse)
def detect_fake_review(req: TextOnlyRequest, db: Session = Depends(get_db)):
    engine = get_ml_engine()
    sent_res = engine.sentiment.predict(req.review_text)

    # Compare against existing stored reviews for duplicate/similarity/burst signals
    existing = db.query(Review).all()
    batch_items = [
        {"review_text": r.review_text, "reviewer_id": r.reviewer_id}
        for r in existing
    ]
    batch_items.append({"review_text": req.review_text, "reviewer_id": req.reviewer_id or ""})
    batch_stats = engine.fake_detector.compute_batch_similarity_and_activity(batch_items)
    target_stat = batch_stats[-1]

    return engine.fake_detector.predict(
        review_text=req.review_text,
        rating=req.rating,
        sentiment_probs=sent_res["probabilities"],
        duplicate_count=int(target_stat["duplicate_count"]),
        max_text_similarity=float(target_stat["max_text_similarity"]),
        reviewer_activity_count=int(target_stat["reviewer_activity_count"]),
    )


@router.get("/dashboard")
def dashboard_overview(
    product_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    return get_dashboard_summary(db=db, product_id=product_id, category=category)


@router.get("/reviews")
def get_reviews(
    search: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    fake_prediction: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    aspect: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    items = list_reviews(
        db=db,
        search=search,
        sentiment=sentiment,
        fake_prediction=fake_prediction,
        product_id=product_id,
        category=category,
        aspect=aspect,
        limit=limit,
    )
    return {"count": len(items), "reviews": items}


@router.get("/products")
def get_products(db: Session = Depends(get_db)):
    items = list_products(db=db)
    return {"count": len(items), "products": items}


@router.post("/compare")
def compare_products(req: CompareProductsRequest, db: Session = Depends(get_db)):
    try:
        return compare_two_products(db=db, product_a_id=req.product_a_id, product_b_id=req.product_b_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/report")
def export_report(
    format: str = Query(default="csv", pattern="^(csv|pdf)$"),
    product_id: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    if format == "csv":
        path = generate_csv_report(db=db, product_id=product_id, category=category)
        return FileResponse(
            path=str(path),
            filename=path.name,
            media_type="text/csv",
        )
    else:
        path = generate_pdf_report(db=db, product_id=product_id, category=category)
        return FileResponse(
            path=str(path),
            filename=path.name,
            media_type="application/pdf",
        )


@router.post("/demo/reset")
def reset_demo_data(clear_all: bool = Query(default=False), db: Session = Depends(get_db)):
    if clear_all:
        db.query(Review).delete()
        db.query(Product).delete()
        db.query(DatasetUpload).delete()
        db.commit()
    res = seed_demo_data_if_empty(db)
    return {
        "message": "Demonstration dataset loaded." if res else "Database already contains reviews.",
        "seeded": res,
    }
