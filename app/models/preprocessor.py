import pandas as pd
import numpy as np
from typing import Dict, Any
import joblib
import logging

logger = logging.getLogger(__name__)

class TransactionPreprocessor:
    def __init__(self):
        self.feature_names = [
            'amount', 'oldbalanceOrg', 'newbalanceOrig', 
            'oldbalanceDest', 'newbalanceDest', 'balance_error_orig',
            'balance_error_dest', 'amount_to_balance_ratio', 
            'is_zero_dest_balance', 'is_zero_orig_balance',
            'amount_log', 'hour', 'is_night',
            'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER'
        ]
    
    def engineer_features(self, transaction_data: Dict[str, Any]) -> np.ndarray:
        """Crée les features dérivées pour une transaction"""
        
        # Features de base
        amount = transaction_data['amount']
        oldbalanceOrg = transaction_data['oldbalanceOrg']
        newbalanceOrig = transaction_data['newbalanceOrig']
        oldbalanceDest = transaction_data['oldbalanceDest']
        newbalanceDest = transaction_data['newbalanceDest']
        step = transaction_data['step']
        transaction_type = transaction_data['type']
        
        # Features dérivées
        balance_error_orig = (oldbalanceOrg - amount) - newbalanceOrig
        balance_error_dest = (oldbalanceDest + amount) - newbalanceDest
        amount_to_balance_ratio = amount / (oldbalanceOrg + 1)
        is_zero_dest_balance = 1 if newbalanceDest == 0 else 0
        is_zero_orig_balance = 1 if newbalanceOrig == 0 else 0
        amount_log = np.log(amount + 1)
        hour = step % 24
        is_night = 1 if (hour >= 22 or hour <= 6) else 0
        
        # Encodage du type de transaction
        type_features = {
            'CASH_OUT': [1, 0, 0, 0],
            'DEBIT': [0, 1, 0, 0],
            'PAYMENT': [0, 0, 1, 0],
            'TRANSFER': [0, 0, 0, 1],
            'CASH_IN': [0, 0, 0, 0]  # Classe de référence
        }
        type_encoded = type_features.get(transaction_type, [0, 0, 0, 0])
        
        # Construction du vecteur de features
        features = [
            amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
            balance_error_orig, balance_error_dest, amount_to_balance_ratio,
            is_zero_dest_balance, is_zero_orig_balance, amount_log, hour, is_night
        ] + type_encoded
        
        return np.array(features).reshape(1, -1)
    
    def validate_transaction(self, transaction_data: Dict[str, Any]) -> bool:
        """Valide les données de transaction"""
        required_fields = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 
                          'oldbalanceDest', 'newbalanceDest', 'step', 'type']
        
        for field in required_fields:
            if field not in transaction_data:
                logger.error(f"Champ manquant: {field}")
                return False
        
        # Validation des types
        try:
            float(transaction_data['amount'])
            float(transaction_data['oldbalanceOrg'])
            float(transaction_data['newbalanceOrig'])
            float(transaction_data['oldbalanceDest'])
            float(transaction_data['newbalanceDest'])
            int(transaction_data['step'])
        except (ValueError, TypeError):
            logger.error("Types de données invalides")
            return False
            
        return True