# ===== 1. Importer les bibliothèques =====
import os
import joblib  # Écrire le modèle dans un fichier
import pandas as pd

from sklearn.ensemble import RandomForestClassifier


# ===== 2. Préparer les données, comme au TP1 =====
df = pd.read_csv("churn_data.csv")

# Transformer les catégories en valeurs numériques
df["abonnement"] = df["abonnement"].map({
    "Basique": 0,
    "Standard": 1,
    "Premium": 2
})

# Sélectionner les variables utilisées par le modèle
colonnes = [
    "age",
    "abonnement",
    "anciennete",
    "consommation"
]

X = df[colonnes]
y = df["churn"]


# ===== 3. Entraîner avec les réglages du champion =====
# random_state=42 : garantit la reproductibilité des résultats
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X, y)


# ===== 4. Enregistrer le modèle là où app.py l'attend =====
# Pas besoin de mlflow.db sur le serveur GitHub :
# on entraîne directement le modèle.

os.makedirs("model", exist_ok=True)

joblib.dump(
    model,
    "model/churn_model.joblib"
)

print("Modèle entraîné et écrit dans model/churn_model.joblib")