import joblib
import tensorflow as tf
import numpy as np
from typing import Optional
import logging
from app.core.config import settings

logger = logging.getLogger(__name__)

class ModelLoader:
    def __init__(self):
        self.xgb_model = None
        self.autoencoder = None
        self.encoder = None
        self.scaler = None
        self.is_loaded = False
    
    def load_models(self):
        """Charge tous les modèles ML"""
        try:
            logger.info("Loading ML models...")
            
            # Chargement du scaler
            self.scaler = joblib.load(settings.SCALER_PATH)
            logger.info("✓ Scaler loaded")
            
            # Chargement de l'autoencodeur
            self.autoencoder = tf.keras.models.load_model(settings.AUTOENCODER_PATH)
            logger.info("✓ Autoencoder loaded")
            
            # Chargement de l'encodeur
            self.encoder = joblib.load(settings.ENCODER_PATH)
            logger.info("✓ Encoder loaded")
            
            # Chargement du modèle XGBoost
            self.xgb_model = joblib.load(settings.MODEL_PATH)
            logger.info("✓ XGBoost model loaded")
            
            self.is_loaded = True
            logger.info("✅ All ML models loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise
    
    def get_model_info(self) -> dict:
        """Retourne les informations des modèles"""
        if not self.is_loaded:
            return {"status": "Models not loaded"}
        
        return {
            "status": "Models loaded",
            "xgboost_model": str(type(self.xgb_model)),
            "autoencoder": str(type(self.autoencoder)),
            "encoder": str(type(self.encoder)),
            "scaler": str(type(self.scaler))
        }

# Instance globale
model_loader = ModelLoader()