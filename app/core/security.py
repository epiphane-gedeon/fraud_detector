from fastapi import HTTPException, status, Depends
from fastapi.security import APIKeyHeader
from typing import Optional
import os

api_key_header = APIKeyHeader(name="X-API-Key")

def verify_api_key(api_key: str = Depends(api_key_header)) -> str:
    """Vérifie la clé API (simplifié pour le POC)"""
    # En production, utiliser une base de données ou un service de secrets
    valid_api_keys = os.getenv("API_KEYS", "").split(",")
    
    if api_key in valid_api_keys or not valid_api_keys[0]:  # Permet le développement sans clé
        return api_key
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Clé API invalide"
        )