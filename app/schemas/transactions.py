from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime
from enum import Enum

class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"

class TransactionBase(BaseModel):
    step: int = Field(..., description="Unité de temps (heures)")
    type: TransactionType = Field(..., description="Type de transaction")
    amount: float = Field(..., ge=0, description="Montant de la transaction")
    oldbalanceOrg: float = Field(..., ge=0, description="Ancien solde émetteur")
    newbalanceOrig: float = Field(..., ge=0, description="Nouveau solde émetteur")
    oldbalanceDest: float = Field(..., ge=0, description="Ancien solde destinataire")
    newbalanceDest: float = Field(..., ge=0, description="Nouveau solde destinataire")
    transaction_id: Optional[str] = None
    customer_id: Optional[str] = None

class TransactionCreate(TransactionBase):
    pass

class FraudPrediction(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    risk_score: float
    recommended_action: str
    explanation: Dict[str, Any]
    inference_time_ms: float
    timestamp: datetime

class BatchPredictionRequest(BaseModel):
    transactions: list[TransactionCreate]

class BatchPredictionResponse(BaseModel):
    predictions: list[FraudPrediction]
    total_transactions: int
    fraud_count: int
    processing_time_ms: float

class HealthResponse(BaseModel):
    status: str
    timestamp: float
    version: str
    model_status: str