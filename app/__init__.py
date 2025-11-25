from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
from typing import Dict, Any

from app.core.config import settings
from app.ml.model_loader import model_loader
from app.api.endpoints import router as api_router
from app.models.schemas import ModelHealth

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting Fraud Detection API...")
    try:
        model_loader.load_models()
        logger.info("✅ Application startup completed")
    except Exception as e:
        logger.error(f"❌ Application startup failed: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down Fraud Detection API...")


# Création de l'application FastAPI
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Système intelligent de détection de fraude bancaire pour le Togo",
    lifespan=lifespan,
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # À restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclusion des routes
app.include_router(api_router, prefix=settings.API_V1_STR)


# Routes de base
@app.get("/")
async def root():
    return {
        "message": "Bienvenue dans le Système de Détection de Fraude Bancaire Togo",
        "version": settings.VERSION,
        "status": "operational",
    }


@app.get("/health")
async def health_check() -> ModelHealth:
    """Endpoint de santé de l'application"""
    try:
        model_info = model_loader.get_model_info()
        return ModelHealth(
            status="healthy",
            model_version=settings.VERSION,
            performance_metrics={
                "f1_score": 0.90,
                "auc_pr": 0.95,
            },  # Valeurs par défaut
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return ModelHealth(status="unhealthy", model_version=settings.VERSION)


@app.get("/info")
async def get_app_info():
    """Retourne les informations de l'application"""
    return {
        "app_name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "model_status": "loaded" if model_loader.is_loaded else "not_loaded",
        "risk_thresholds": {
            "low": settings.LOW_RISK_THRESHOLD,
            "high": settings.HIGH_RISK_THRESHOLD,
        },
    }


# Gestionnaire d'erreurs global
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Global error handler: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Une erreur interne est survenue"},
    )


# Export des objets principaux
__all__ = ["app", "health_check", "root", "get_app_info"]
