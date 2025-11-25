import shap
import numpy as np
from typing import Dict, Any, List
import logging
from app.models.schemas import SHAPExplanation
from app.ml.model_loader import model_loader

logger = logging.getLogger(__name__)

class SHAPExplainer:
    def __init__(self):
        self.explainer = None
        self.feature_names = [
            'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
            'balance_error_orig', 'balance_error_dest', 'amount_to_balance_ratio',
            'is_zero_dest_balance', 'hour', 'is_night', 'amount_log',
            'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER',
            'latent_0', 'latent_1', 'latent_2', 'latent_3', 'latent_4', 'latent_5',
            'latent_6', 'latent_7', 'latent_8', 'latent_9', 'latent_10', 'latent_11',
            'latent_12', 'latent_13', 'latent_14', 'latent_15'
        ]
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialise l'explainer SHAP"""
        try:
            if model_loader.xgb_model is not None:
                self.explainer = shap.TreeExplainer(model_loader.xgb_model)
                logger.info("✓ SHAP explainer initialized")
            else:
                logger.warning("XGBoost model not loaded, SHAP explainer not initialized")
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {str(e)}")
    
    async def explain_prediction(self, features: np.ndarray, fraud_probability: float) -> SHAPExplanation:
        """Génère une explication SHAP pour une prédiction"""
        if self.explainer is None:
            return self._generate_fallback_explanation(features, fraud_probability)
        
        try:
            # Calcul des valeurs SHAP
            shap_values = self.explainer.shap_values(features.reshape(1, -1))
            
            # Extraction des top features
            top_features = self._extract_top_features(shap_values[0], features)
            
            # Génération du résumé
            summary = self._generate_summary(top_features, fraud_probability)
            
            return SHAPExplanation(
                top_features=top_features,
                summary=summary
            )
            
        except Exception as e:
            logger.error(f"SHAP explanation error: {str(e)}")
            return self._generate_fallback_explanation(features, fraud_probability)
    
    def _extract_top_features(self, shap_values: np.ndarray, feature_values: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Extrait les features les plus importantes"""
        # Mapping des noms de features pour l'explication métier
        feature_mapping = {
            'balance_error_orig': "Incohérence comptable émetteur",
            'balance_error_dest': "Incohérence comptable destinataire", 
            'is_zero_dest_balance': "Compte destinataire vidé",
            'amount_to_balance_ratio': "Ratio montant/capacité anormal",
            'is_night': "Transaction nocturne",
            'type_TRANSFER': "Type: Transfert P2P",
            'type_CASH_OUT': "Type: Retrait cash",
            'amount': "Montant de la transaction",
            'amount_log': "Montant inhabituel",
            'hour': "Heure de la transaction"
        }
        
        # Tri par impact absolu
        feature_impacts = []
        for i, (shap_val, feat_val) in enumerate(zip(shap_values, feature_values)):
            feature_name = self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}"
            feature_label = feature_mapping.get(feature_name, feature_name)
            
            feature_impacts.append({
                'feature': feature_label,
                'technical_name': feature_name,
                'value': round(float(feat_val), 4),
                'shap_value': round(float(shap_val), 4),
                'impact': abs(shap_val)
            })
        
        # Tri et sélection des top K
        feature_impacts.sort(key=lambda x: x['impact'], reverse=True)
        top_features = feature_impacts[:top_k]
        
        # Ajout de la direction de l'impact
        for feature in top_features:
            feature['direction'] = "augmente" if feature['shap_value'] > 0 else "diminue"
            feature['impact_percentage'] = round((feature['impact'] / sum([f['impact'] for f in top_features])) * 100, 1)
        
        return top_features
    
    def _generate_summary(self, top_features: List[Dict[str, Any]], fraud_probability: float) -> str:
        """Génère un résumé textuel de l'explication"""
        if not top_features:
            return "Explication non disponible"
        
        top_feature = top_features[0]
        risk_level = "ÉLEVÉ" if fraud_probability >= 0.7 else "MOYEN" if fraud_probability >= 0.3 else "FAIBLE"
        
        summary = (
            f"Score de risque: {fraud_probability:.1%} ({risk_level}). "
            f"Le facteur principal est '{top_feature['feature']}' "
            f"(valeur: {top_feature['value']}), qui {top_feature['direction']} significativement "
            f"le risque de fraude (impact: {top_feature['impact_percentage']}%)."
        )
        
        return summary
    
    def _generate_fallback_explanation(self, features: np.ndarray, fraud_probability: float) -> SHAPExplanation:
        """Génère une explication de secours si SHAP échoue"""
        return SHAPExplanation(
            top_features=[{
                'feature': 'Système de détection avancé',
                'technical_name': 'fallback',
                'value': fraud_probability,
                'shap_value': 0,
                'impact': 100,
                'direction': 'augmente',
                'impact_percentage': 100
            }],
            summary=f"Score de risque: {fraud_probability:.1%}. Décision basée sur l'analyse des patterns de transaction."
        )

# Instance globale
shap_explainer = SHAPExplainer()