from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class TransactionType(str, Enum):
    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Action(str, Enum):
    APPROVE = "APPROVE"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class TransactionRequest(BaseModel):
    transaction_id: str = Field(..., description="Unique transaction identifier")
    step: int = Field(..., description="Hour of the transaction (0-743)")
    type: TransactionType = Field(..., description="Type of transaction")
    amount: float = Field(..., ge=0, description="Transaction amount")
    oldbalanceOrg: float = Field(
        ..., ge=0, description="Originator balance before transaction"
    )
    newbalanceOrig: float = Field(
        ..., ge=0, description="Originator balance after transaction"
    )
    oldbalanceDest: float = Field(
        ..., ge=0, description="Destination balance before transaction"
    )
    newbalanceDest: float = Field(
        ..., ge=0, description="Destination balance after transaction"
    )


class FraudPrediction(BaseModel):
    transaction_id: str
    is_fraud: bool
    fraud_probability: float = Field(..., ge=0, le=1)
    risk_level: RiskLevel
    recommended_action: Action
    inference_time_ms: float
    timestamp: datetime
    explanation: Optional[Dict[str, Any]] = None


class SHAPExplanation(BaseModel):
    top_features: List[Dict[str, Any]]
    summary: str
    force_plot_data: Optional[Dict[str, Any]] = None


class ModelHealth(BaseModel):
    status: str
    model_version: str
    last_training: Optional[datetime] = None
    performance_metrics: Optional[Dict[str, float]] = None


class BatchPredictionRequest(BaseModel):
    transactions: List[TransactionRequest]


class BatchPredictionResponse(BaseModel):
    predictions: List[FraudPrediction]
    batch_processing_time_ms: float
    total_transactions: int
    fraud_count: int
