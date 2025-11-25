import numpy as np
import time
from datetime import datetime
from typing import Dict, Any, List, Tuple
import logging
from app.models.schemas import TransactionRequest, FraudPrediction, RiskLevel, Action
from app.services.data_processing import data_processor
from app.ml.model_loader import model_loader
from app.services.shap_explainer import shap_explainer

logger = logging.getLogger(__name__)


class FraudDetectionService:
    def __init__(self):
        self.model_loader = model_loader
        self.data_processor = data_processor
        self.shap_explainer = shap_explainer

    async def predict_single_transaction(
        self, transaction: TransactionRequest
    ) -> FraudPrediction:
        """Prédiction pour une transaction unique"""
        start_time = time.time()

        try:
            # Feature engineering
            features = self.data_processor.engineer_features(transaction)
            features_scaled = self.model_loader.scaler.transform([features])

            # Extraction features latentes
            features_encoded = self.model_loader.encoder.predict(
                features_scaled, verbose=0
            )

            # Concaténation
            features_final = np.hstack([features_scaled, features_encoded])

            # Prédiction
            fraud_probability = float(
                self.model_loader.xgb_model.predict_proba(features_final)[0, 1]
            )

            # Détermination du risque et action
            risk_level, action, is_fraud = self._determine_risk_level(fraud_probability)

            # Génération explication SHAP
            explanation = await self.shap_explainer.explain_prediction(
                features_final[0], fraud_probability
            )

            inference_time = (time.time() - start_time) * 1000

            return FraudPrediction(
                transaction_id=transaction.transaction_id,
                is_fraud=bool(is_fraud),
                fraud_probability=round(float(fraud_probability), 4),
                risk_level=risk_level,
                recommended_action=action,
                inference_time_ms=round(float(inference_time), 2),
                timestamp=datetime.now(),
                explanation=explanation.dict() if explanation else None,
            )

        except Exception as e:
            logger.error(
                f"Prediction error for transaction {transaction.transaction_id}: {str(e)}"
            )
            raise

    async def predict_batch_transactions(
        self, transactions: List[TransactionRequest]
    ) -> List[FraudPrediction]:
        """Prédiction pour un batch de transactions"""
        batch_start_time = time.time()
        predictions = []

        for transaction in transactions:
            prediction = await self.predict_single_transaction(transaction)
            predictions.append(prediction)

        batch_processing_time = (time.time() - batch_start_time) * 1000
        logger.info(
            f"Batch processing completed: {len(transactions)} transactions in {batch_processing_time:.2f}ms"
        )

        return predictions

    def _determine_risk_level(
        self, fraud_probability: float
    ) -> Tuple[RiskLevel, Action, bool]:
        """Détermine le niveau de risque basé sur la probabilité"""
        if fraud_probability >= 0.7:  # CRITIQUE
            return RiskLevel.HIGH, Action.BLOCK, True
        elif fraud_probability >= 0.3:  # MOYEN
            return RiskLevel.MEDIUM, Action.REVIEW, False
        else:  # FAIBLE
            return RiskLevel.LOW, Action.APPROVE, False


# Instance globale du service
fraud_detection_service = FraudDetectionService()
