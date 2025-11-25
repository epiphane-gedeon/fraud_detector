import numpy as np
import pandas as pd
from typing import Dict, Any, List
import logging
from app.models.schemas import TransactionRequest

logger = logging.getLogger(__name__)


class DataProcessor:
    def __init__(self):
        self.feature_names = [
            "step",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "balance_error_orig",
            "balance_error_dest",
            "amount_to_balance_ratio",
            "is_zero_dest_balance",
            "hour",
            "is_night",
            "amount_log",
            "type_CASH_OUT",
            "type_DEBIT",
            "type_PAYMENT",
            "type_TRANSFER",
        ]

    def engineer_features(self, transaction: TransactionRequest) -> np.ndarray:
        """Feature engineering pour une transaction unique"""
        try:
            # Calcul des features dérivées
            balance_error_orig = (
                transaction.oldbalanceOrg - transaction.amount
            ) - transaction.newbalanceOrig
            balance_error_dest = (
                transaction.oldbalanceDest + transaction.amount
            ) - transaction.newbalanceDest
            amount_to_balance_ratio = transaction.amount / (
                transaction.oldbalanceOrg + 1
            )
            is_zero_dest_balance = 1 if transaction.newbalanceDest == 0 else 0
            hour = transaction.step % 24
            is_night = 1 if (hour >= 22 or hour <= 6) else 0
            amount_log = np.log(transaction.amount + 1)

            # Encodage one-hot du type
            type_encoding = self._encode_transaction_type(transaction.type)

            # Assemblage final
            features = [
                transaction.step,
                transaction.amount,
                transaction.oldbalanceOrg,
                transaction.newbalanceOrig,
                transaction.oldbalanceDest,
                transaction.newbalanceDest,
                balance_error_orig,
                balance_error_dest,
                amount_to_balance_ratio,
                is_zero_dest_balance,
                hour,
                is_night,
                amount_log,
            ] + type_encoding

            return np.array(features, dtype=np.float32)

        except Exception as e:
            logger.error(f"Error in feature engineering: {str(e)}")
            raise

    def _encode_transaction_type(self, transaction_type: str) -> List[int]:
        """Encodage one-hot du type de transaction (drop_first=True, donc CASH_IN est la référence)"""
        # Ordre: type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER
        encoding = {
            "CASH_OUT": [1, 0, 0, 0],
            "DEBIT": [0, 1, 0, 0],
            "PAYMENT": [0, 0, 1, 0],
            "TRANSFER": [0, 0, 0, 1],
            "CASH_IN": [0, 0, 0, 0],  # référence (drop_first)
        }
        return encoding.get(transaction_type, [0, 0, 0, 0])

    def prepare_batch_features(
        self, transactions: List[TransactionRequest]
    ) -> np.ndarray:
        """Préparation des features pour un batch de transactions"""
        features_list = []
        for transaction in transactions:
            features = self.engineer_features(transaction)
            features_list.append(features)

        return np.array(features_list)


# Instance globale
data_processor = DataProcessor()
