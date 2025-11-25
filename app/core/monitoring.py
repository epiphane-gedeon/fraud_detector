from prometheus_client import Counter, Histogram, generate_latest, REGISTRY
from fastapi import Request, Response
import time

# Métriques
PREDICTIONS_COUNTER = Counter(
    'fraud_predictions_total',
    'Total des prédictions de fraude',
    ['is_fraud', 'risk_level']
)

PREDICTION_DURATION = Histogram(
    'fraud_prediction_duration_seconds',
    'Durée des prédictions de fraude'
)

ERRORS_COUNTER = Counter(
    'fraud_errors_total',
    'Total des erreurs',
    ['error_type']
)

def increment_predictions_counter(is_fraud: bool, probability: float):
    """Incrémente le compteur de prédictions"""
    risk_level = "high" if probability >= 0.7 else "medium" if probability >= 0.3 else "low"
    PREDICTIONS_COUNTER.labels(
        is_fraud=str(is_fraud).lower(),
        risk_level=risk_level
    ).inc()

async def metrics_middleware(request: Request, call_next):
    """Middleware pour collecter les métriques"""
    start_time = time.time()
    
    try:
        response = await call_next(request)
        
        # Mesurer la durée
        duration = time.time() - start_time
        PREDICTION_DURATION.observe(duration)
        
        return response
        
    except Exception as e:
        ERRORS_COUNTER.labels(error_type=type(e).__name__).inc()
        raise

def setup_metrics(app):
    """Configure les endpoints de métriques"""
    
    @app.get("/metrics")
    async def metrics():
        return Response(
            generate_latest(REGISTRY),
            media_type="text/plain"
        )