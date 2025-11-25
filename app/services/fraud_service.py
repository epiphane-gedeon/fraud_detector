from typing import List, Dict, Any
import time
from datetime import datetime

from app.models.ml_models import fraud_model
from app.models.preprocessor import TransactionPreprocessor
from app.schemas.transactions import TransactionCreate, FraudPrediction, BatchPredictionResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)

class FraudDetectionService:
    def __init__(self):
        self.preprocessor = TransactionPreprocessor()
        self.model = fraud_model
    
    async def predict_single(self, transaction: TransactionCreate) -> FraudPrediction:
        """Prédit le risque de fraude pour une transaction unique"""
        
        if not self.model.is_loaded:
            raise RuntimeError("Système de détection non disponible")
        
        # Validation des données
        transaction_dict = transaction.dict()
        if not self.preprocessor.validate_transaction(transaction_dict):
            raise ValueError("Données de transaction invalides")
        
        # Feature engineering
        features = self.preprocessor.engineer_features(transaction_dict)
        
        # Prédiction
        (is_fraud, probability, risk_level, 
         action, inference_time, explanation) = self.model.predict(features)
        
        # Logging
        logger.info(
            f"Prédiction fraude - ID: {transaction.transaction_id}, "
            f"Probabilité: {probability:.3f}, Décision: {is_fraud}, "
            f"Temps: {inference_time:.2f}ms"
        )
        
        return FraudPrediction(
            transaction_id=transaction.transaction_id or f"TXN_{int(time.time())}",
            is_fraud=is_fraud,
            fraud_probability=probability,
            risk_level=risk_level,
            risk_score=probability,
            recommended_action=action,
            explanation=explanation,
            inference_time_ms=inference_time,
            timestamp=datetime.now()
        )
    
    async def predict_batch(self, transactions: List[TransactionCreate]) -> BatchPredictionResponse:
        """Prédit le risque de fraude pour un lot de transactions"""
        
        start_time = time.time()
        predictions = []
        fraud_count = 0
        
        for transaction in transactions:
            try:
                prediction = await self.predict_single(transaction)
                predictions.append(prediction)
                
                if prediction.is_fraud:
                    fraud_count += 1
                    
            except Exception as e:
                logger.error(f"Erreur sur transaction {transaction.transaction_id}: {e}")
                # Créer une prédiction d'erreur
                error_prediction = FraudPrediction(
                    transaction_id=transaction.transaction_id or "UNKNOWN",
                    is_fraud=False,
                    fraud_probability=0.0,
                    risk_level="ERREUR",
                    risk_score=0.0,
                    recommended_action="VERIFIER_MANUEL",
                    explanation={"error": str(e)},
                    inference_time_ms=0,
                    timestamp=datetime.now()
                )
                predictions.append(error_prediction)
        
        processing_time = (time.time() - start_time) * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_transactions=len(transactions),
            fraud_count=fraud_count,
            processing_time_ms=processing_time
        )
    
    def get_model_status(self) -> Dict[str, Any]:
        """Retourne le statut du modèle"""
        return {
            "loaded": self.model.is_loaded,
            "model_type": "Hybride AE+XGBoost",
            "version": "1.0",
            "performance": {
                "expected_f1": 0.90,
                "expected_auc_pr": 0.95,
                "inference_time_ms": "< 20"
            }
        }

# Instance globale du service
fraud_service = FraudDetectionService()