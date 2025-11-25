import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Dense, Input
import joblib
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionTrainer:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.autoencoder = None
        self.encoder = None
        self.xgb_model = None

    def load_and_preprocess_data(self):
        """Charge et prétraite les données"""
        logger.info("Loading data...")
        df = pd.read_csv(self.data_path)

        # Feature engineering
        df = self._engineer_features(df)

        # Sélection des features
        feature_cols = [
            c
            for c in df.columns
            if c not in ["isFraud", "isFlaggedFraud", "nameOrig", "nameDest"]
        ]
        X = df[feature_cols]
        y = df["isFraud"]

        return X, y, feature_cols

    def _engineer_features(self, df):
        """Feature engineering similaire à l'API"""
        df["balance_error_orig"] = (df["oldbalanceOrg"] - df["amount"]) - df[
            "newbalanceOrig"
        ]
        df["balance_error_dest"] = (df["oldbalanceDest"] + df["amount"]) - df[
            "newbalanceDest"
        ]
        df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
        df["is_zero_dest_balance"] = (df["newbalanceDest"] == 0).astype(int)
        df["hour"] = df["step"] % 24
        df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 6)).astype(int)
        df["amount_log"] = np.log(df["amount"] + 1)

        # One-Hot Encoding
        df = pd.get_dummies(df, columns=["type"], drop_first=True)

        return df

    def train_autoencoder(self, X_train):
        """Entraîne l'autoencodeur sur les transactions légitimes"""
        logger.info("Training Autoencoder...")

        input_dim = X_train.shape[1]

        # Construction de l'autoencodeur
        input_layer = Input(shape=(input_dim,))
        encoded = Dense(64, activation="relu")(input_layer)
        encoded = Dense(32, activation="relu")(encoded)
        encoded = Dense(16, activation="relu", name="bottleneck")(encoded)
        decoded = Dense(32, activation="relu")(encoded)
        decoded = Dense(64, activation="relu")(decoded)
        decoded = Dense(input_dim, activation="linear")(decoded)

        self.autoencoder = Model(inputs=input_layer, outputs=decoded)
        self.autoencoder.compile(optimizer="adam", loss="mse")

        # Entraînement uniquement sur légitimes
        self.autoencoder.fit(
            X_train, X_train, epochs=50, batch_size=256, validation_split=0.2, verbose=1
        )

        # Extraction de l'encodeur
        self.encoder = Model(
            inputs=self.autoencoder.input,
            outputs=self.autoencoder.get_layer("bottleneck").output,
        )

    def train_xgboost(self, X_train, y_train):
        """Entraîne le modèle XGBoost"""
        logger.info("Training XGBoost...")

        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        self.xgb_model = xgb.XGBClassifier(
            max_depth=6,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=1,
            min_child_weight=5,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
        )

        self.xgb_model.fit(X_train, y_train)

    def evaluate_model(self, X_test, y_test):
        """Évalue le modèle"""
        logger.info("Evaluating model...")

        # Extraction features latentes
        X_test_encoded = self.encoder.predict(X_test, verbose=0)
        X_test_final = np.hstack([X_test, X_test_encoded])

        # Prédictions
        y_pred = self.xgb_model.predict(X_test_final)
        y_pred_proba = self.xgb_model.predict_proba(X_test_final)[:, 1]

        # Métriques
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc_pr = average_precision_score(y_test, y_pred_proba)

        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1-Score: {f1:.4f}")
        logger.info(f"AUC-PR: {auc_pr:.4f}")

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "auc_pr": auc_pr,
        }

    def save_models(self, output_dir="models"):
        """Sauvegarde tous les modèles"""
        os.makedirs(output_dir, exist_ok=True)

        joblib.dump(self.scaler, f"{output_dir}/scaler.pkl")
        self.autoencoder.save(f"{output_dir}/autoencoder.keras")  # Format moderne
        joblib.dump(self.encoder, f"{output_dir}/encoder.pkl")
        joblib.dump(self.xgb_model, f"{output_dir}/xgboost_hybrid.pkl")

        logger.info("✅ All models saved successfully")

    def train_complete_pipeline(self):
        """Pipeline complet d'entraînement"""
        # Chargement des données
        X, y, feature_cols = self.load_and_preprocess_data()

        # Split train-test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        # Standardisation
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # SMOTE
        smote = SMOTE(sampling_strategy=0.1, random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(
            X_train_scaled, y_train
        )

        # Entraînement Autoencoder
        self.train_autoencoder(X_train_resampled[y_train_resampled == 0])

        # Extraction features latentes
        X_train_encoded = self.encoder.predict(X_train_resampled, verbose=0)
        X_test_encoded = self.encoder.predict(X_test_scaled, verbose=0)

        X_train_final = np.hstack([X_train_resampled, X_train_encoded])
        X_test_final = np.hstack([X_test_scaled, X_test_encoded])

        # Entraînement XGBoost
        self.train_xgboost(X_train_final, y_train_resampled)

        # Évaluation
        metrics = self.evaluate_model(X_test_scaled, y_test)

        # Sauvegarde
        self.save_models()

        return metrics


if __name__ == "__main__":
    trainer = FraudDetectionTrainer("data/paysim_transactions.csv")
    metrics = trainer.train_complete_pipeline()
    print("Training completed with metrics:", metrics)
