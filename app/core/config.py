import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # API Configuration
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Fraud Detection System Togo"
    VERSION: str = "1.0.0"

    # ML Model Paths
    MODEL_PATH: str = "models/xgboost_hybrid.pkl"
    AUTOENCODER_PATH: str = "models/autoencoder.keras"
    ENCODER_PATH: str = "models/encoder.pkl"
    SCALER_PATH: str = "models/scaler.pkl"

    # API Security
    SECRET_KEY: str = "your-secret-key-here"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # Database (if needed)
    DATABASE_URL: Optional[str] = None

    # Risk Thresholds
    LOW_RISK_THRESHOLD: float = 0.3
    HIGH_RISK_THRESHOLD: float = 0.7

    class Config:
        case_sensitive = True
        env_file = ".env"


settings = Settings()
