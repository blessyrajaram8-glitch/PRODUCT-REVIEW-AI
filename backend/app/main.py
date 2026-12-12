"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import APP_NAME, CORS_ORIGINS
from app.database.db import SessionLocal, init_db
from app.ml.engine import get_ml_engine
from app.routes.api import router as api_router
from app.services.review_service import seed_demo_data_if_empty

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    engine = get_ml_engine()
    db = SessionLocal()
    try:
        engine.persist_metrics_to_db(db)
        seed_demo_data_if_empty(db)
    finally:
        db.close()
    logger.info("Application startup complete. Transformer status: %s", engine.sentiment.transformer_status)
    yield


app = FastAPI(
    title=APP_NAME,
    description="AI-Powered Product Review Analysis Using Aspect-Based Sentiment Analysis and Fake Review Detection",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
def root():
    return {
        "project": APP_NAME,
        "docs_url": "/docs",
        "health_url": "/api/health",
    }
