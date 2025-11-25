from fastapi import APIRouter, HTTPException, status, Depends
from typing import List
import logging

from app.models.schemas import (
    TransactionRequest,
    FraudPrediction,
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelHealth,
)
from app.services.fraud_detection import fraud_detection_service
from app.core.security import verify_api_key

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/predict",
    response_model=FraudPrediction,
    summary="Détection de fraude pour une transaction",
    description="Analyse une transaction et retourne un score de risque de fraude",
)
async def predict_fraud(
    transaction: TransactionRequest,
    # api_key: str = Depends(verify_api_key)  # Décommenter pour activer l'authentification
):
    """Endpoint pour la prédiction de fraude sur une transaction unique"""
    try:
        prediction = await fraud_detection_service.predict_single_transaction(
            transaction
        )
        return prediction
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la prédiction: {str(e)}",
        )


@router.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    summary="Détection de fraude par lot",
    description="Analyse un lot de transactions et retourne les prédictions",
)
async def predict_batch_fraud(
    batch_request: BatchPredictionRequest,
    # api_key: str = Depends(verify_api_key)
):
    """Endpoint pour la prédiction de fraude sur un lot de transactions"""
    try:
        predictions = await fraud_detection_service.predict_batch_transactions(
            batch_request.transactions
        )

        fraud_count = sum(1 for p in predictions if p.is_fraud)

        return BatchPredictionResponse(
            predictions=predictions,
            batch_processing_time_ms=sum(p.inference_time_ms for p in predictions),
            total_transactions=len(predictions),
            fraud_count=fraud_count,
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la prédiction par lot: {str(e)}",
        )


@router.get(
    "/health",
    response_model=ModelHealth,
    summary="Santé du système",
    description="Vérifie l'état des modèles ML et de l'API",
)
async def health_check():
    """Endpoint de santé détaillé"""
    try:
        from app import health_check as app_health_check

        return await app_health_check()
    except Exception as e:
        logger.error(f"Health check error: {str(e)}")
        return ModelHealth(status="unhealthy", model_version="unknown")


@router.get("/model-info")
async def get_model_info():
    """Retourne les informations sur les modèles chargés"""
    try:
        from app.ml.model_loader import model_loader

        return model_loader.get_model_info()
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de la récupération des informations du modèle: {str(e)}",
        )
