import requests
import json

# Configuration
BASE_URL = "http://localhost:8000/api/v1"

def test_health():
    """Test l'endpoint de santé"""
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:", response.json())
    return response.status_code == 200

def test_single_prediction():
    """Test une prédiction unique"""
    transaction = {
        "step": 48,
        "type": "TRANSFER",
        "amount": 1500000,
        "oldbalanceOrg": 2000000,
        "newbalanceOrig": 500000,
        "oldbalanceDest": 50000,
        "newbalanceDest": 0,
        "transaction_id": "TEST_001",
        "customer_id": "CUST_123"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=transaction)
    result = response.json()
    print("Single Prediction:", json.dumps(result, indent=2))
    return response.status_code == 200

def test_batch_prediction():
    """Test une prédiction par lot"""
    transactions = {
        "transactions": [
            {
                "step": 48,
                "type": "TRANSFER",
                "amount": 1500000,
                "oldbalanceOrg": 2000000,
                "newbalanceOrig": 500000,
                "oldbalanceDest": 50000,
                "newbalanceDest": 0,
                "transaction_id": "TEST_001"
            },
            {
                "step": 12,
                "type": "PAYMENT",
                "amount": 50000,
                "oldbalanceOrg": 1000000,
                "newbalanceOrig": 950000,
                "oldbalanceDest": 50000,
                "newbalanceDest": 100000,
                "transaction_id": "TEST_002"
            }
        ]
    }
    
    response = requests.post(f"{BASE_URL}/predict-batch", json=transactions)
    result = response.json()
    print("Batch Prediction:", json.dumps(result, indent=2))
    return response.status_code == 200

if __name__ == "__main__":
    print("🧪 Test de l'API de détection de fraude...")
    
    try:
        # Tests
        health_ok = test_health()
        single_ok = test_single_prediction()
        batch_ok = test_batch_prediction()
        
        print(f"\n📊 Résultats des tests:")
        print(f"Health Check: {'✅' if health_ok else '❌'}")
        print(f"Single Prediction: {'✅' if single_ok else '❌'}")
        print(f"Batch Prediction: {'✅' if batch_ok else '❌'}")
        
    except Exception as e:
        print(f"❌ Erreur lors des tests: {e}")