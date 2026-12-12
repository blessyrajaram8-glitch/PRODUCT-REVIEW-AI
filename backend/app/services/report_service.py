"""CSV and PDF report generation services."""

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Optional

from fpdf import FPDF
from sqlalchemy.orm import Session

from app.config import REPORTS_DIR
from app.services.review_service import get_dashboard_summary, list_reviews


def _safe_latin1(text: str) -> str:
    """Replace unsupported Unicode characters cleanly for built-in PDF Helvetica fonts."""
    if text is None:
        return ""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2605": " stars",
        "\u2022": "-",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def generate_csv_report(
    db: Session,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
) -> Path:
    """Export analyzed reviews to a CSV file in reports/ and return its path."""
    reviews = list_reviews(db, product_id=product_id, category=category, limit=5000)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"review_analysis_report_{timestamp}.csv"
    out_path = REPORTS_DIR / filename

    fieldnames = [
        "Review_ID",
        "Product_ID",
        "Product_Name",
        "Category",
        "Rating",
        "Review_Date",
        "Reviewer_ID",
        "Is_Duplicate",
        "Is_Demo",
        "Sentiment_Label",
        "Sentiment_Confidence",
        "Detected_Aspects",
        "Fake_Prediction",
        "Fake_Confidence",
        "Review_Text",
        "Explanation",
    ]

    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in reviews:
            aspects_str = "; ".join(
                f"{a['aspect']}: {a['sentiment']} ({int(round(a['confidence'] * 100))}%)"
                for a in r.get("aspects", [])
            )
            writer.writerow({
                "Review_ID": r["review_id"],
                "Product_ID": r["product_id"],
                "Product_Name": r["product_name"],
                "Category": r["category"],
                "Rating": r["rating"] if r["rating"] is not None else "",
                "Review_Date": r["review_date"] or "",
                "Reviewer_ID": r["reviewer_id"] or "",
                "Is_Duplicate": r["is_duplicate"],
                "Is_Demo": r["is_demo"],
                "Sentiment_Label": r["sentiment_label"] or "",
                "Sentiment_Confidence": r["sentiment_confidence"] or "",
                "Detected_Aspects": aspects_str,
                "Fake_Prediction": r["fake_prediction"] or "",
                "Fake_Confidence": r["fake_confidence"] or "",
                "Review_Text": r["review_text"],
                "Explanation": r["explanation"] or "",
            })

    return out_path


def generate_pdf_report(
    db: Session,
    product_id: Optional[str] = None,
    category: Optional[str] = None,
) -> Path:
    """Export executive summary, aspect breakdown, model metrics, and review samples to PDF."""
    summary = get_dashboard_summary(db, product_id=product_id, category=category)
    reviews = list_reviews(db, product_id=product_id, category=category, limit=40)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"review_analysis_report_{timestamp}.pdf"
    out_path = REPORTS_DIR / filename

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(15, 39, 77)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_xy(12, 8)
    pdf.cell(0, 7, "AI-Powered Product Review Analysis Report", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_x(12)
    scope_label = f"Product: {product_id or 'All Products'} | Category: {category or 'All'} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    pdf.cell(0, 6, _safe_latin1(scope_label), ln=True)

    pdf.set_text_color(20, 30, 50)
    pdf.set_y(36)

    # KPI Summary
    kpis = summary["kpis"]
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Executive Summary", ln=True)
    pdf.set_font("Helvetica", "", 10)
    kpi_lines = [
        f"Total Reviews Analyzed: {kpis['analyzed_reviews']} (Demo: {kpis['demo_reviews']}, User Uploaded: {kpis['user_uploaded_reviews']})",
        f"Sentiment Breakdown: Positive={kpis['positive_reviews']} | Negative={kpis['negative_reviews']} | Neutral={kpis['neutral_reviews']}",
        f"Authenticity Assessment: Likely Genuine={kpis['genuine_reviews']} | Potentially Suspicious={kpis['suspicious_reviews']}",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, _safe_latin1(line), ln=True)

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Aspect-Based Sentiment Breakdown", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(235, 241, 249)
    pdf.cell(52, 7, "Aspect", border=1, fill=True)
    pdf.cell(30, 7, "Positive", border=1, fill=True, align="C")
    pdf.cell(30, 7, "Negative", border=1, fill=True, align="C")
    pdf.cell(30, 7, "Neutral", border=1, fill=True, align="C")
    pdf.cell(30, 7, "Total", border=1, fill=True, align="C", ln=True)

    pdf.set_font("Helvetica", "", 9)
    for row in summary["aspect_sentiment"]:
        pdf.cell(52, 6, _safe_latin1(row["aspect"]), border=1)
        pdf.cell(30, 6, str(row["positive"]), border=1, align="C")
        pdf.cell(30, 6, str(row["negative"]), border=1, align="C")
        pdf.cell(30, 6, str(row["neutral"]), border=1, align="C")
        pdf.cell(30, 6, str(row["total"]), border=1, align="C", ln=True)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Evaluated ML Model Performance (Held-Out Test Split)", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for m in summary["model_status"]["metrics"]:
        line = (
            f"- {m['model_name']} [{m['task_type']}]: "
            f"Acc={m['accuracy']:.2%}, Prec={m['precision']:.2%}, Rec={m['recall']:.2%}, F1={m['f1_score']:.2%} "
            f"(Train/Val/Test={m['train_size']}/{m['val_size']}/{m['test_size']})"
        )
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 5, _safe_latin1(line))

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Sample Analyzed Reviews & Explanations", ln=True)
    pdf.set_font("Helvetica", "", 8.5)
    for idx, rev in enumerate(reviews[:20], start=1):
        aspects_str = ", ".join(f"{a['aspect']}: {a['sentiment']}" for a in rev.get("aspects", [])) or "None"
        header = (
            f"#{idx} [{rev['product_id']} - {rev['product_name']}] "
            f"Rating: {rev['rating'] or 'N/A'} | Sentiment: {rev['sentiment_label']} | "
            f"Authenticity: {rev['fake_prediction']}"
        )
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.5, _safe_latin1(header))
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.5, _safe_latin1(f"Review: {rev['review_text']}"))
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.5, _safe_latin1(f"Aspects: {aspects_str}"))
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 4.5, _safe_latin1(f"Explanation: {rev['explanation'] or ''}"))
        pdf.ln(2)

    pdf.output(str(out_path))
    return out_path
