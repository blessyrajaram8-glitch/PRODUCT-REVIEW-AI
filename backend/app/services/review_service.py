"""Business logic for review ingestion, batch analysis, dashboard aggregation, and product comparison."""

import json
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy.orm import Session, joinedload

from app.config import SAMPLE_DATA_PATH
from app.ml.datasets import ASPECT_CATEGORIES
from app.ml.engine import get_ml_engine
from app.ml.preprocessing import clean_text, tokenize_text, validate_and_prepare_dataframe
from app.models.entities import AnalysisResult, DatasetUpload, Product, Review


def _upsert_product(db: Session, product_id: str, product_name: str, category: str) -> Product:
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if prod is None:
        prod = Product(product_id=product_id, product_name=product_name, category=category)
        db.add(prod)
        db.flush()
    else:
        if product_name and prod.product_name == prod.product_id:
            prod.product_name = product_name
        if category and prod.category == "General":
            prod.category = category
    return prod


def _serialize_review(rev: Review) -> Dict[str, Any]:
    ana = rev.analysis
    aspects = json.loads(ana.aspects_json) if ana and ana.aspects_json else []
    fake_signals = json.loads(ana.fake_signals_json) if ana and ana.fake_signals_json else []
    tokens = json.loads(rev.tokens_json) if rev.tokens_json else []

    return {
        "review_id": rev.id,
        "dataset_id": rev.dataset_id,
        "product_id": rev.product_id,
        "product_name": rev.product_name,
        "category": rev.category,
        "review_text": rev.review_text,
        "cleaned_text": rev.cleaned_text,
        "tokens": tokens,
        "rating": rev.rating,
        "review_date": rev.review_date,
        "reviewer_id": rev.reviewer_id,
        "is_duplicate": rev.is_duplicate,
        "is_demo": rev.is_demo,
        "sentiment_label": ana.sentiment_label if ana else None,
        "sentiment_confidence": ana.sentiment_confidence if ana else None,
        "sentiment_model_used": ana.sentiment_model_used if ana else None,
        "aspects": aspects,
        "fake_prediction": ana.fake_prediction if ana else None,
        "fake_confidence": ana.fake_confidence if ana else None,
        "fake_signals": fake_signals,
        "fake_model_used": ana.fake_model_used if ana else None,
        "explanation": ana.explanation if ana else None,
        "created_at": rev.created_at.isoformat() if rev.created_at else None,
    }


def analyze_review_records(db: Session, review_ids: Optional[List[int]] = None, reanalyze: bool = False) -> int:
    """Run Sentiment + ABSA + Fake Review detection across target DB review records using batch similarity."""
    engine = get_ml_engine()

    all_reviews = db.query(Review).options(joinedload(Review.analysis)).all()
    if not all_reviews:
        return 0

    # Compute batch similarity, duplicate count, and reviewer activity across ALL stored reviews
    batch_inputs = [
        {
            "id": r.id,
            "review_text": r.review_text,
            "reviewer_id": r.reviewer_id,
        }
        for r in all_reviews
    ]
    batch_stats = engine.fake_detector.compute_batch_similarity_and_activity(batch_inputs)
    stats_by_id = {r.id: batch_stats[i] for i, r in enumerate(all_reviews)}

    target_set = set(review_ids) if review_ids is not None else None
    analyzed_count = 0

    for rev in all_reviews:
        if target_set is not None and rev.id not in target_set:
            continue
        if rev.analysis is not None and not reanalyze:
            continue

        b_stat = stats_by_id.get(rev.id, {})
        result = engine.analyze_complete(
            review_text=rev.review_text,
            rating=rev.rating,
            duplicate_count=int(b_stat.get("duplicate_count", 1)),
            max_text_similarity=float(b_stat.get("max_text_similarity", 0.15)),
            reviewer_activity_count=int(b_stat.get("reviewer_activity_count", 1)),
        )

        sent = result["sentiment"]
        absa = result["absa"]
        fake = result["fake"]

        if rev.analysis is None:
            ana = AnalysisResult(
                review_id=rev.id,
                sentiment_label=sent["sentiment_label"],
                sentiment_confidence=sent["confidence"],
                sentiment_model_used=sent["model_used"],
                aspects_json=json.dumps(absa["aspects"]),
                fake_prediction=fake["prediction"],
                fake_confidence=fake["confidence"],
                fake_signals_json=json.dumps(fake["signals"]),
                fake_model_used=fake["model_used"],
                explanation=result["explanation"],
            )
            db.add(ana)
        else:
            rev.analysis.sentiment_label = sent["sentiment_label"]
            rev.analysis.sentiment_confidence = sent["confidence"]
            rev.analysis.sentiment_model_used = sent["model_used"]
            rev.analysis.aspects_json = json.dumps(absa["aspects"])
            rev.analysis.fake_prediction = fake["prediction"]
            rev.analysis.fake_confidence = fake["confidence"]
            rev.analysis.fake_signals_json = json.dumps(fake["signals"])
            rev.analysis.fake_model_used = fake["model_used"]
            rev.analysis.explanation = result["explanation"]

        analyzed_count += 1

    db.commit()
    return analyzed_count


def ingest_dataframe(
    db: Session,
    df: pd.DataFrame,
    filename: str,
    default_category: str = "General",
    is_demo: bool = False,
    auto_analyze: bool = True,
) -> Dict[str, Any]:
    """Validate CSV DataFrame, persist dataset/products/reviews, and optionally analyze."""
    prepared_df, stats = validate_and_prepare_dataframe(df, default_category=default_category)

    dataset = DatasetUpload(
        filename=filename,
        category=default_category,
        total_rows=stats["total_rows"],
        valid_rows=stats["valid_rows"],
        duplicate_rows=stats["duplicate_rows"],
        is_demo=is_demo,
    )
    db.add(dataset)
    db.flush()

    created_ids: List[int] = []
    preview: List[Dict[str, Any]] = []

    for _, row in prepared_df.iterrows():
        pid = str(row["product_id"])
        pname = str(row["product_name"])
        cat = str(row["category"])
        _upsert_product(db, pid, pname, cat)

        tokens = tokenize_text(str(row["review_text"]), remove_stopwords=True)
        rating_val = None if pd.isna(row["rating"]) else float(row["rating"])

        rev = Review(
            dataset_id=dataset.id,
            product_id=pid,
            product_name=pname,
            category=cat,
            review_text=str(row["review_text"]),
            cleaned_text=str(row["cleaned_text"]),
            tokens_json=json.dumps(tokens),
            rating=rating_val,
            review_date=str(row["review_date"] or ""),
            reviewer_id=str(row["reviewer_id"] or ""),
            is_duplicate=bool(row["is_duplicate"]),
            is_demo=is_demo,
        )
        db.add(rev)
        db.flush()
        created_ids.append(rev.id)

        if len(preview) < 15:
            preview.append({
                "review_id": rev.id,
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "review_text": rev.review_text,
                "rating": rating_val,
                "review_date": rev.review_date,
                "reviewer_id": rev.reviewer_id,
                "is_duplicate": rev.is_duplicate,
            })

    db.commit()

    analyzed_count = 0
    if auto_analyze and created_ids:
        analyzed_count = analyze_review_records(db, review_ids=created_ids, reanalyze=True)

    return {
        "dataset_id": dataset.id,
        "filename": filename,
        "category": default_category,
        "total_rows": stats["total_rows"],
        "valid_rows": stats["valid_rows"],
        "duplicate_rows": stats["duplicate_rows"],
        "missing_values_handled": stats["missing_values_handled"],
        "is_demo": is_demo,
        "preview": preview,
        "analyzed_count": analyzed_count,
    }


def seed_demo_data_if_empty(db: Session) -> Optional[Dict[str, Any]]:
    """Seed sample_reviews.csv once on initial startup if database has no reviews yet."""
    existing_count = db.query(Review).count()
    if existing_count > 0:
        return None
    if not SAMPLE_DATA_PATH.exists():
        return None
    df = pd.read_csv(SAMPLE_DATA_PATH)
    return ingest_dataframe(
        db=db,
        df=df,
        filename="sample_reviews.csv (Demonstration Dataset)",
        default_category="Electronics",
        is_demo=True,
        auto_analyze=True,
    )


def create_and_analyze_single_review(
    db: Session,
    product_id: str,
    product_name: str,
    category: str,
    review_text: str,
    rating: Optional[float] = None,
    review_date: Optional[str] = None,
    reviewer_id: Optional[str] = None,
    save_to_db: bool = True,
) -> Dict[str, Any]:
    """Preprocess, optionally persist, and run full AI analysis on a single review."""
    engine = get_ml_engine()
    cleaned = clean_text(review_text, keep_punctuation=False)
    tokens = tokenize_text(review_text, remove_stopwords=True)

    if not save_to_db:
        res = engine.analyze_complete(review_text=review_text, rating=rating)
        return {
            "review_id": None,
            "product_id": product_id,
            "product_name": product_name,
            "category": category,
            "review_text": review_text,
            "cleaned_text": cleaned,
            "tokens": tokens,
            "rating": rating,
            "review_date": review_date,
            "reviewer_id": reviewer_id,
            "is_duplicate": False,
            "is_demo": False,
            "sentiment_label": res["sentiment"]["sentiment_label"],
            "sentiment_confidence": res["sentiment"]["confidence"],
            "sentiment_model_used": res["sentiment"]["model_used"],
            "aspects": res["absa"]["aspects"],
            "fake_prediction": res["fake"]["prediction"],
            "fake_confidence": res["fake"]["confidence"],
            "fake_signals": res["fake"]["signals"],
            "fake_model_used": res["fake"]["model_used"],
            "explanation": res["explanation"],
        }

    _upsert_product(db, product_id, product_name, category)

    # Check if duplicate against existing DB reviews
    existing_match = db.query(Review).filter(Review.cleaned_text == cleaned).first()
    is_dup = existing_match is not None

    rev = Review(
        dataset_id=None,
        product_id=product_id,
        product_name=product_name,
        category=category,
        review_text=review_text,
        cleaned_text=cleaned,
        tokens_json=json.dumps(tokens),
        rating=rating,
        review_date=review_date or "",
        reviewer_id=reviewer_id or "",
        is_duplicate=is_dup,
        is_demo=False,
    )
    db.add(rev)
    db.commit()
    db.refresh(rev)

    analyze_review_records(db, review_ids=[rev.id], reanalyze=True)
    db.refresh(rev)
    rev_loaded = (
        db.query(Review)
        .options(joinedload(Review.analysis))
        .filter(Review.id == rev.id)
        .first()
    )
    return _serialize_review(rev_loaded)


def get_dashboard_summary(
    db: Session,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate KPI counts, sentiment distribution, aspect breakdown, rating chart, and model metrics."""
    query = db.query(Review).options(joinedload(Review.analysis))
    if product_id:
        query = query.filter(Review.product_id == product_id)
    if category and category != "All":
        query = query.filter(Review.category == category)

    reviews = query.all()
    analyzed = [r for r in reviews if r.analysis is not None]

    total = len(reviews)
    pos = sum(1 for r in analyzed if r.analysis.sentiment_label == "Positive")
    neg = sum(1 for r in analyzed if r.analysis.sentiment_label == "Negative")
    neu = sum(1 for r in analyzed if r.analysis.sentiment_label == "Neutral")
    suspicious = sum(1 for r in analyzed if r.analysis.fake_prediction == "Potentially suspicious")
    genuine = sum(1 for r in analyzed if r.analysis.fake_prediction == "Likely genuine")
    demo_count = sum(1 for r in reviews if r.is_demo)

    # Aspect-wise sentiment aggregation
    aspect_stats: Dict[str, Dict[str, int]] = {
        asp: {"Positive": 0, "Negative": 0, "Neutral": 0, "Total": 0}
        for asp in ASPECT_CATEGORIES
    }
    for r in analyzed:
        aspects = json.loads(r.analysis.aspects_json) if r.analysis.aspects_json else []
        for item in aspects:
            asp = item.get("aspect")
            sent = item.get("sentiment")
            if asp in aspect_stats and sent in ("Positive", "Negative", "Neutral"):
                aspect_stats[asp][sent] += 1
                aspect_stats[asp]["Total"] += 1

    aspect_chart = [
        {
            "aspect": asp,
            "positive": vals["Positive"],
            "negative": vals["Negative"],
            "neutral": vals["Neutral"],
            "total": vals["Total"],
            "net_score": vals["Positive"] - vals["Negative"],
        }
        for asp, vals in aspect_stats.items()
    ]

    appreciated = sorted(
        [a for a in aspect_chart if a["positive"] > 0],
        key=lambda x: (x["positive"], x["net_score"]),
        reverse=True,
    )[:4]
    criticized = sorted(
        [a for a in aspect_chart if a["negative"] > 0],
        key=lambda x: (x["negative"], -x["net_score"]),
        reverse=True,
    )[:4]

    # Product rating analysis
    prod_groups: Dict[str, Dict[str, Any]] = {}
    for r in reviews:
        entry = prod_groups.setdefault(
            r.product_id,
            {
                "product_id": r.product_id,
                "product_name": r.product_name,
                "category": r.category,
                "ratings": [],
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "suspicious": 0,
                "total": 0,
            },
        )
        entry["total"] += 1
        if r.rating is not None:
            entry["ratings"].append(float(r.rating))
        if r.analysis is not None:
            s = r.analysis.sentiment_label
            if s == "Positive":
                entry["positive"] += 1
            elif s == "Negative":
                entry["negative"] += 1
            else:
                entry["neutral"] += 1
            if r.analysis.fake_prediction == "Potentially suspicious":
                entry["suspicious"] += 1

    product_ratings = []
    for p in prod_groups.values():
        avg_rating = round(sum(p["ratings"]) / len(p["ratings"]), 2) if p["ratings"] else 0.0
        product_ratings.append({
            "product_id": p["product_id"],
            "product_name": p["product_name"],
            "category": p["category"],
            "avg_rating": avg_rating,
            "total_reviews": p["total"],
            "positive": p["positive"],
            "negative": p["negative"],
            "neutral": p["neutral"],
            "suspicious": p["suspicious"],
            "suspicious_pct": round((p["suspicious"] / p["total"]) * 100, 1) if p["total"] else 0.0,
        })

    # Rating distribution (1★..5★)
    rating_dist = [{"stars": f"{s} Star", "count": 0} for s in range(1, 6)]
    for r in reviews:
        if r.rating is not None:
            idx = min(max(int(round(r.rating)), 1), 5) - 1
            rating_dist[idx]["count"] += 1

    engine = get_ml_engine()

    return {
        "kpis": {
            "total_reviews": total,
            "analyzed_reviews": len(analyzed),
            "positive_reviews": pos,
            "negative_reviews": neg,
            "neutral_reviews": neu,
            "suspicious_reviews": suspicious,
            "genuine_reviews": genuine,
            "demo_reviews": demo_count,
            "user_uploaded_reviews": total - demo_count,
        },
        "sentiment_distribution": [
            {"name": "Positive", "value": pos},
            {"name": "Negative", "value": neg},
            {"name": "Neutral", "value": neu},
        ],
        "fake_distribution": [
            {"name": "Likely genuine", "value": genuine},
            {"name": "Potentially suspicious", "value": suspicious},
        ],
        "aspect_sentiment": aspect_chart,
        "most_appreciated_aspects": appreciated,
        "most_criticized_aspects": criticized,
        "product_ratings": product_ratings,
        "rating_distribution": rating_dist,
        "model_status": {
            "transformer": engine.sentiment.transformer_status,
            "metrics": engine.get_metrics_summary(),
        },
        "uploads": [
            {
                "id": u.id,
                "filename": u.filename,
                "category": u.category,
                "total_rows": u.total_rows,
                "valid_rows": u.valid_rows,
                "duplicate_rows": u.duplicate_rows,
                "is_demo": u.is_demo,
                "uploaded_at": u.uploaded_at.isoformat() if u.uploaded_at else None,
            }
            for u in db.query(DatasetUpload).order_by(DatasetUpload.uploaded_at.desc()).all()
        ],
    }


def list_reviews(
    db: Session,
    search: Optional[str] = None,
    sentiment: Optional[str] = None,
    fake_prediction: Optional[str] = None,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
    aspect: Optional[str] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """Query stored reviews with search and multi-facet filtering."""
    query = db.query(Review).options(joinedload(Review.analysis)).order_by(Review.id.desc())
    if product_id and product_id != "All":
        query = query.filter(Review.product_id == product_id)
    if category and category != "All":
        query = query.filter(Review.category == category)

    rows = query.all()
    filtered: List[Dict[str, Any]] = []
    search_low = search.strip().lower() if search else ""

    for r in rows:
        item = _serialize_review(r)
        if sentiment and sentiment != "All" and item["sentiment_label"] != sentiment:
            continue
        if fake_prediction and fake_prediction != "All" and item["fake_prediction"] != fake_prediction:
            continue
        if aspect and aspect != "All":
            if not any(a["aspect"] == aspect for a in item["aspects"]):
                continue
        if search_low:
            haystack = (
                f"{item['product_id']} {item['product_name']} "
                f"{item['review_text']} {item['reviewer_id'] or ''}"
            ).lower()
            if search_low not in haystack:
                continue
        filtered.append(item)
        if len(filtered) >= limit:
            break

    return filtered


def list_products(db: Session) -> List[Dict[str, Any]]:
    """Return all products along with quick review & rating stats."""
    products = db.query(Product).order_by(Product.product_id.asc()).all()
    results: List[Dict[str, Any]] = []
    for p in products:
        reviews = (
            db.query(Review)
            .options(joinedload(Review.analysis))
            .filter(Review.product_id == p.product_id)
            .all()
        )
        ratings = [float(r.rating) for r in reviews if r.rating is not None]
        susp = sum(
            1 for r in reviews if r.analysis and r.analysis.fake_prediction == "Potentially suspicious"
        )
        pos = sum(1 for r in reviews if r.analysis and r.analysis.sentiment_label == "Positive")
        results.append({
            "product_id": p.product_id,
            "product_name": p.product_name,
            "category": p.category,
            "review_count": len(reviews),
            "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else 0.0,
            "positive_pct": round((pos / len(reviews)) * 100, 1) if reviews else 0.0,
            "suspicious_pct": round((susp / len(reviews)) * 100, 1) if reviews else 0.0,
        })
    return results


def _compute_product_profile(db: Session, product_id: str) -> Dict[str, Any]:
    prod = db.query(Product).filter(Product.product_id == product_id).first()
    if prod is None:
        raise ValueError(f"Product '{product_id}' not found.")

    reviews = (
        db.query(Review)
        .options(joinedload(Review.analysis))
        .filter(Review.product_id == product_id)
        .all()
    )
    total = len(reviews)
    analyzed = [r for r in reviews if r.analysis is not None]
    ratings = [float(r.rating) for r in reviews if r.rating is not None]

    pos = sum(1 for r in analyzed if r.analysis.sentiment_label == "Positive")
    neg = sum(1 for r in analyzed if r.analysis.sentiment_label == "Negative")
    neu = sum(1 for r in analyzed if r.analysis.sentiment_label == "Neutral")
    suspicious = sum(1 for r in analyzed if r.analysis.fake_prediction == "Potentially suspicious")

    overall_sentiment_score = round(((pos - neg) / max(len(analyzed), 1)) * 50 + 50, 1)  # 0-100 scale
    positive_pct = round((pos / max(len(analyzed), 1)) * 100, 1)
    suspicious_pct = round((suspicious / max(len(analyzed), 1)) * 100, 1)

    aspect_scores: Dict[str, Dict[str, Any]] = {}
    for asp in ASPECT_CATEGORIES:
        asp_pos = 0
        asp_neg = 0
        asp_neu = 0
        for r in analyzed:
            aspects = json.loads(r.analysis.aspects_json) if r.analysis.aspects_json else []
            for a in aspects:
                if a.get("aspect") == asp:
                    if a.get("sentiment") == "Positive":
                        asp_pos += 1
                    elif a.get("sentiment") == "Negative":
                        asp_neg += 1
                    else:
                        asp_neu += 1
        asp_total = asp_pos + asp_neg + asp_neu
        score = round(((asp_pos - asp_neg) / asp_total) * 50 + 50, 1) if asp_total > 0 else None
        aspect_scores[asp] = {
            "positive": asp_pos,
            "negative": asp_neg,
            "neutral": asp_neu,
            "mentions": asp_total,
            "positive_pct": round((asp_pos / asp_total) * 100, 1) if asp_total > 0 else None,
            "score": score,
        }

    return {
        "product_id": prod.product_id,
        "product_name": prod.product_name,
        "category": prod.category,
        "total_reviews": total,
        "avg_rating": round(sum(ratings) / len(ratings), 2) if ratings else 0.0,
        "overall_sentiment_score": overall_sentiment_score,
        "positive_pct": positive_pct,
        "negative_pct": round((neg / max(len(analyzed), 1)) * 100, 1),
        "neutral_pct": round((neu / max(len(analyzed), 1)) * 100, 1),
        "suspicious_reviews": suspicious,
        "suspicious_pct": suspicious_pct,
        "aspects": aspect_scores,
    }


def compare_two_products(db: Session, product_a_id: str, product_b_id: str) -> Dict[str, Any]:
    """Compare two products across overall sentiment, key aspects, and suspicious review percentage."""
    if product_a_id == product_b_id:
        raise ValueError("Please select two different products to compare.")

    prof_a = _compute_product_profile(db, product_a_id)
    prof_b = _compute_product_profile(db, product_b_id)

    comparison_aspects = ["Camera", "Battery", "Display", "Product Quality", "Performance", "Price", "Delivery", "Customer Service"]
    chart_data = [
        {
            "metric": "Overall Sentiment",
            "product_a": prof_a["overall_sentiment_score"],
            "product_b": prof_b["overall_sentiment_score"],
        }
    ]
    for asp in comparison_aspects:
        chart_data.append({
            "metric": asp,
            "product_a": prof_a["aspects"][asp]["score"] if prof_a["aspects"][asp]["score"] is not None else 0,
            "product_b": prof_b["aspects"][asp]["score"] if prof_b["aspects"][asp]["score"] is not None else 0,
        })

    # Determine recommendation winner balancing sentiment and authenticity
    score_a = prof_a["overall_sentiment_score"] - 0.5 * prof_a["suspicious_pct"]
    score_b = prof_b["overall_sentiment_score"] - 0.5 * prof_b["suspicious_pct"]
    winner = prof_a["product_name"] if score_a >= score_b else prof_b["product_name"]

    return {
        "product_a": prof_a,
        "product_b": prof_b,
        "chart_data": chart_data,
        "recommended_product": winner,
        "summary": (
            f"{prof_a['product_name']} has {prof_a['positive_pct']}% positive sentiment and "
            f"{prof_a['suspicious_pct']}% suspicious reviews, compared to {prof_b['product_name']} "
            f"with {prof_b['positive_pct']}% positive sentiment and {prof_b['suspicious_pct']}% suspicious reviews."
        ),
    }
