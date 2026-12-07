import os
import joblib

print("Chargement des dépendances MLflow (cela peut prendre quelques secondes)...", flush=True)
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")

print("Récupération du modèle 'churn-model@champion' depuis le Registry...", flush=True)
model = mlflow.sklearn.load_model("models:/churn-model@champion")

print("Exportation en cours...", flush=True)
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/churn_model.joblib")

print("✅ Champion exporté avec succès dans model/churn_model.joblib")
