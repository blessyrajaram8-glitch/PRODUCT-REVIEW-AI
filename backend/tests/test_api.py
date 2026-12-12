"""Automated API integration tests covering all FastAPI endpoints and ML workflows."""

import io
from fastapi.testclient import TestClient

from app.main import app


def test_health_and_metrics():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"

        m_res = client.get("/api/metrics")
        assert m_res.status_code == 200
        models = m_res.json()["models"]
        assert len(models) >= 4
        for m in models:
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0
            assert m["train_size"] > 0 and m["val_size"] > 0 and m["test_size"] > 0


def test_sentiment_aspect_and_fake_endpoints():
    with TestClient(app) as client:
        # Sentiment
        s_res = client.post(
            "/api/sentiment",
            json={"review_text": "Outstanding camera and gorgeous display!"},
        )
        assert s_res.status_code == 200
        assert s_res.json()["sentiment_label"] == "Positive"

        # Aspect-Based Sentiment Analysis
        a_res = client.post(
            "/api/aspect-analysis",
            json={"review_text": "The camera is excellent, but the battery drains quickly."},
        )
        assert a_res.status_code == 200
        aspects = {item["aspect"]: item["sentiment"] for item in a_res.json()["aspects"]}
        assert aspects.get("Camera") == "Positive"
        assert aspects.get("Battery") == "Negative"

        # Fake Review Detection (Rating mismatch + hype)
        f_res = client.post(
            "/api/fake-review-detection",
            json={
                "review_text": "Worst device ever, battery died and screen broke immediately.",
                "rating": 5,
            },
        )
        assert f_res.status_code == 200
        assert f_res.json()["prediction"] == "Potentially suspicious"


def test_upload_analyze_dashboard_compare_and_reports():
    with TestClient(app) as client:
        # CSV upload
        csv_content = (
            "Product_ID,Product_Name,Review_Text,Rating,Review_Date,Reviewer_ID\n"
            "TEST-1,TestPhone Z,Great camera and bright display though price is steep.,4,2026-03-01,U101\n"
            "TEST-2,TestPhone Y,Terrible battery and slow delivery.,1,2026-03-02,U102\n"
        )
        files = {"file": ("test_upload.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
        up_res = client.post("/api/upload", data={"category": "Smartphones"}, files=files)
        assert up_res.status_code == 200
        up_data = up_res.json()
        assert up_data["valid_rows"] == 2
        assert up_data["analyzed_count"] == 2

        # Single review analyze
        an_res = client.post(
            "/api/analyze",
            json={
                "product_id": "TEST-1",
                "product_name": "TestPhone Z",
                "category": "Smartphones",
                "review_text": "Battery lasts all day and customer service was very polite.",
                "rating": 5,
                "save_to_db": True,
            },
        )
        assert an_res.status_code == 200
        assert an_res.json()["review_id"] is not None
        assert an_res.json()["explanation"]

        # Dashboard, Reviews, Products
        dash_res = client.get("/api/dashboard")
        assert dash_res.status_code == 200
        assert dash_res.json()["kpis"]["total_reviews"] >= 3

        rev_res = client.get("/api/reviews?search=TestPhone")
        assert rev_res.status_code == 200
        assert rev_res.json()["count"] >= 2

        prod_res = client.get("/api/products")
        assert prod_res.status_code == 200
        assert prod_res.json()["count"] >= 2

        # Compare
        cmp_res = client.post(
            "/api/compare",
            json={"product_a_id": "TEST-1", "product_b_id": "TEST-2"},
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["recommended_product"]

        # Reports CSV & PDF
        csv_rep = client.get("/api/report?format=csv")
        assert csv_rep.status_code == 200
        assert "Review_ID" in csv_rep.text

        pdf_rep = client.get("/api/report?format=pdf")
        assert pdf_rep.status_code == 200
        assert pdf_rep.content[:4] == b"%PDF"
