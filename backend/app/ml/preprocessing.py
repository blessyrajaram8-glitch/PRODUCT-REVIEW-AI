"""Data preprocessing and NLP text normalization utilities."""

import html
import re
from typing import Any, Dict, List, Tuple

import nltk
import pandas as pd

# Ensure negation and discourse words are preserved during stopword filtering
PRESERVE_WORDS = {
    "not", "no", "nor", "never", "neither", "nothing", "nowhere", "hardly",
    "barely", "scarcely", "but", "however", "although", "though", "yet",
    "whereas", "while", "despite", "too", "very", "more", "most", "less",
}

FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "in", "on", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "of", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "other", "some", "such", "only", "own",
    "same", "so", "than", "s", "t", "just", "don", "now", "as", "and", "or",
}


def _get_stopwords() -> set:
    try:
        from nltk.corpus import stopwords
        sw = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            sw = set(stopwords.words("english"))
        except Exception:
            sw = set(FALLBACK_STOPWORDS)
    return sw - PRESERVE_WORDS


def clean_text(text: Any, keep_punctuation: bool = False) -> str:
    """Clean raw review text: decode HTML, strip URLs, lowercase, handle special chars."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    raw = str(text)
    raw = html.unescape(raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"https?://\S+|www\.\S+", " ", raw)
    raw = raw.lower()
    # Expand common contractions for cleaner negation handling
    raw = re.sub(r"\bdon't\b", "do not", raw)
    raw = re.sub(r"\bdoesn't\b", "does not", raw)
    raw = re.sub(r"\bdidn't\b", "did not", raw)
    raw = re.sub(r"\bwon't\b", "will not", raw)
    raw = re.sub(r"\bcan't\b", "can not", raw)
    raw = re.sub(r"\bcouldn't\b", "could not", raw)
    raw = re.sub(r"\bisn't\b", "is not", raw)
    raw = re.sub(r"\baren't\b", "are not", raw)
    raw = re.sub(r"\bwasn't\b", "was not", raw)
    raw = re.sub(r"\bweren't\b", "were not", raw)
    raw = re.sub(r"n't\b", " not", raw)

    if keep_punctuation:
        raw = re.sub(r"[^a-z0-9\s.,!?;:'\-]", " ", raw)
    else:
        raw = re.sub(r"[^a-z0-9\s]", " ", raw)

    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def tokenize_text(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize cleaned text using NLTK word_tokenize with regex fallback."""
    cleaned = clean_text(text, keep_punctuation=False)
    if not cleaned:
        return []

    try:
        tokens = nltk.word_tokenize(cleaned)
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            tokens = nltk.word_tokenize(cleaned)
        except Exception:
            tokens = re.findall(r"[a-z0-9]+", cleaned)

    tokens = [tok for tok in tokens if tok.isalnum() and len(tok) > 1]
    if remove_stopwords:
        sw = _get_stopwords()
        tokens = [tok for tok in tokens if tok not in sw]
    return tokens


def split_into_clauses(text: str) -> List[str]:
    """Split a review into aspect-bearing clauses along sentence and discourse boundaries."""
    if not text:
        return []

    normalized = clean_text(text, keep_punctuation=True)
    try:
        sentences = nltk.sent_tokenize(normalized)
    except Exception:
        sentences = re.split(r"[.!?]+", normalized)

    clauses: List[str] = []
    discourse_pattern = re.compile(
        r"(?:,\s*|\s+)(?:\bbut\b|\bhowever\b|\balthough\b|\bthough\b|\byet\b|\bwhereas\b|\bwhile\b|\band\b(?=\s+(?:the|my|its|camera|battery|display|screen|price|performance|quality|delivery|shipping|customer|service|support|build|sound|audio)))|;",
        flags=re.IGNORECASE,
    )

    for sent in sentences:
        sent = sent.strip(" .,!?")
        if not sent:
            continue
        parts = discourse_pattern.split(sent)
        for part in parts:
            part_clean = part.strip(" .,!?;:")
            if len(part_clean.split()) >= 2:
                clauses.append(part_clean)
            elif clauses and part_clean:
                clauses[-1] = f"{clauses[-1]} {part_clean}".strip()

    return clauses if clauses else [normalized.strip(" .,!?")]


def normalize_for_dedup(text: str) -> str:
    """Canonical representation for exact/normalized duplicate review detection."""
    return re.sub(r"\s+", " ", clean_text(text, keep_punctuation=False)).strip()


def validate_and_prepare_dataframe(
    df: pd.DataFrame,
    default_category: str = "General",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Validate uploaded CSV columns, handle missing values, and flag duplicates."""
    if df is None or df.empty:
        raise ValueError("Uploaded CSV file is empty.")

    # Map flexible column names to canonical schema
    col_map = {}
    canonical_aliases = {
        "product_id": ["product_id", "productid", "prod_id", "sku", "asin"],
        "product_name": ["product_name", "productname", "product", "title", "item_name"],
        "category": ["category", "product_category", "dept", "department"],
        "review_text": ["review_text", "review", "text", "comment", "body", "content", "feedback"],
        "rating": ["rating", "stars", "score", "star_rating"],
        "review_date": ["review_date", "date", "created_at", "timestamp"],
        "reviewer_id": ["reviewer_id", "user_id", "author_id", "customer_id", "reviewer"],
    }

    lower_cols = {c.strip().lower(): c for c in df.columns}
    for canonical, aliases in canonical_aliases.items():
        for alias in aliases:
            if alias in lower_cols:
                col_map[lower_cols[alias]] = canonical
                break

    work = df.rename(columns=col_map).copy()

    if "review_text" not in work.columns:
        raise ValueError(
            "CSV must include a 'Review_Text' column (e.g., Review_Text, review, or text)."
        )

    if "product_id" not in work.columns and "product_name" not in work.columns:
        raise ValueError(
            "CSV must include at least 'Product_ID' or 'Product_Name'."
        )

    total_rows = len(work)
    missing_handled = 0

    # Drop rows with completely missing or whitespace-only review text
    work["review_text"] = work["review_text"].astype(str)
    empty_mask = work["review_text"].isna() | (work["review_text"].str.strip().isin(["", "nan", "none", "null"]))
    missing_handled += int(empty_mask.sum())
    work = work[~empty_mask].copy()

    if work.empty:
        raise ValueError("No valid non-empty review rows found in CSV.")

    # Fill missing Product_ID / Product_Name
    if "product_id" not in work.columns:
        work["product_id"] = work["product_name"].astype(str).str.upper().str.replace(r"[^A-Z0-9]+", "-", regex=True).str[:16]
        missing_handled += len(work)
    else:
        missing_pid = work["product_id"].isna() | (work["product_id"].astype(str).str.strip().isin(["", "nan", "None"]))
        missing_handled += int(missing_pid.sum())
        work.loc[missing_pid, "product_id"] = [f"PROD-{i+1}" for i in range(int(missing_pid.sum()))]
        work["product_id"] = work["product_id"].astype(str).str.strip()

    if "product_name" not in work.columns:
        work["product_name"] = work["product_id"]
        missing_handled += len(work)
    else:
        missing_pname = work["product_name"].isna() | (work["product_name"].astype(str).str.strip().isin(["", "nan", "None"]))
        missing_handled += int(missing_pname.sum())
        work.loc[missing_pname, "product_name"] = work.loc[missing_pname, "product_id"]
        work["product_name"] = work["product_name"].astype(str).str.strip()

    # Category handling
    if "category" not in work.columns:
        work["category"] = default_category
    else:
        missing_cat = work["category"].isna() | (work["category"].astype(str).str.strip().isin(["", "nan", "None"]))
        missing_handled += int(missing_cat.sum())
        work.loc[missing_cat, "category"] = default_category
        work["category"] = work["category"].astype(str).str.strip()

    # Rating coercion & missing value handling
    if "rating" not in work.columns:
        work["rating"] = None
    else:
        coerced = pd.to_numeric(work["rating"], errors="coerce")
        invalid_ratings = coerced.isna() & work["rating"].notna()
        missing_handled += int(invalid_ratings.sum() + coerced.isna().sum())
        coerced = coerced.clip(lower=1.0, upper=5.0)
        work["rating"] = coerced

    # Date & Reviewer_ID handling
    if "review_date" not in work.columns:
        work["review_date"] = ""
    else:
        missing_dt = work["review_date"].isna()
        missing_handled += int(missing_dt.sum())
        work["review_date"] = work["review_date"].fillna("").astype(str).str.strip()

    if "reviewer_id" not in work.columns:
        work["reviewer_id"] = ""
    else:
        missing_rev = work["reviewer_id"].isna()
        missing_handled += int(missing_rev.sum())
        work["reviewer_id"] = work["reviewer_id"].fillna("").astype(str).str.strip()

    # Preprocessing columns + duplicate detection
    work["cleaned_text"] = work["review_text"].apply(lambda x: clean_text(x, keep_punctuation=False))
    work["dedup_key"] = work["review_text"].apply(normalize_for_dedup)
    work["is_duplicate"] = work.duplicated(subset=["dedup_key"], keep=False)
    duplicate_rows = int(work.duplicated(subset=["dedup_key"], keep="first").sum())

    stats = {
        "total_rows": total_rows,
        "valid_rows": len(work),
        "duplicate_rows": duplicate_rows,
        "missing_values_handled": missing_handled,
    }
    return work, stats
