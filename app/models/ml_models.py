import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from typing import Tuple, Dict, Any
import time
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)

class FraudDetectionModel:
    def __init__(self):
        self.scaler = None
        self.encoder = None
        self.xgb_model = None
        self.autoencoder = None
        self.is_loaded = False
        self.load_models()
    
    def load_models(self):
        """Charge tous les modèles entraînés"""
        try:
            logger.info("Chargement des modèles ML...")
            
            self.scaler = joblib.load(settings.SCALER_PATH)
            self.encoder = joblib.load(settings.ENCODER_PATH)
            self.xgb_model = joblib.load(settings.XGBOOST_PATH)
            self.autoencoder = load_model(settings.AUTOENCODER_PATH)
            
            self.is_loaded = True
            logger.info("✓ Modèles chargés avec succès")
            
        except Exception as e:
            logger.error(f"Erreur lors du chargement des modèles: {e}")
            self.is_loaded = False
    
    def predict(self, features: np.ndarray) -> Tuple[bool, float, Dict[str, Any]]:
        """
        Prédit si une transaction est frauduleuse
        
        Returns:
            tuple: (is_fraud, probability, explanation)
        """
        if not self.is_loaded:
            raise RuntimeError("Modèles non chargés")
        
        start_time = time.time()
        
        try:
            # Standardisation
            features_scaled = self.scaler.transform(features)
            
            # Encodage par l'autoencodeur
            features_encoded = self.encoder.predict(features_scaled, verbose=0)
            
            # Concaténation features originales + latentes
            features_final = np.concatenate([features_scaled, features_encoded], axis=1)
            
            # Prédiction XGBoost
            fraud_probability = self.xgb_model.predict_proba(features_final)[0, 1]
            
            # Décision basée sur le seuil
            is_fraud = fraud_probability >= 0.5
            
            # Niveau de risque
            if fraud_probability >= 0.7:
                risk_level = "CRITIQUE"
                action = "BLOQUER_IMMEDIATEMENT"
            elif fraud_probability >= 0.3:
                risk_level = "MOYEN"
                action = "METTRE_EN_ATTENTE_VERIFICATION"
            else:
                risk_level = "FAIBLE"
                action = "AUTORISER"
            
            # Temps d'inférence
            inference_time = (time.time() - start_time) * 1000
            
            # Explication (simplifiée - à enrichir avec SHAP)
            explanation = {
                "top_features": self._get_top_features(features_scaled[0]),
                "risk_factors": self._get_risk_factors(features_scaled[0], fraud_probability),
                "confidence": min(fraud_probability * 100, 99.9)
            }
            
            return is_fraud, fraud_probability, risk_level, action, inference_time, explanation
            
        except Exception as e:
            logger.error(f"Erreur lors de la prédiction: {e}")
            raise
    
    def _get_top_features(self, features: np.ndarray) -> list:
        """Extrait les features les plus importantes (simplifié)"""
        # À remplacer par une analyse SHAP réelle
        important_features = [
            "balance_error_orig",
            "balance_error_dest", 
            "is_zero_dest_balance",
            "amount",
            "amount_to_balance_ratio"
        ]
        return important_features[:3]
    
    def _get_risk_factors(self, features: np.ndarray, probability: float) -> list:
        """Identifie les facteurs de risque"""
        risk_factors = []
        
        # Logique simplifiée pour identifier les risques
        if features[5] > 1000:  # balance_error_orig
            risk_factors.append("Incohérence importante du solde émetteur")
        
        if features[8] == 1:  # is_zero_dest_balance
            risk_factors.append("Compte destinataire vidé après transaction")
        
        if features[7] > 0.8:  # amount_to_balance_ratio
            risk_factors.append("Montant élevé par rapport au solde")
        
        if features[12] == 1:  # is_night
            risk_factors.append("Transaction effectuée de nuit")
        
        return risk_factors

# Instance globale du modèle
fraud_model = FraudDetectionModel()