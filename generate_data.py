import pandas as pd # pandas : construire et manipuler le tableau
import numpy as np # numpy : générer des valeurs aléatoires
# Graine aléatoire : elle fixe le point de départ du générateur,
# pour que les mêmes données soient recréées à chaque exécution
# (reproductibilité). Le nombre 42 n'a rien de magique.
np.random.seed(42)
n = 500 # nombre de clients fictifs
# Chaque colonne ci-dessous est une FEATURE (donnée d'entrée du modèle)
data = pd.DataFrame({
"age": np.random.randint(18, 70, n), # âge entre 18 et 70 ans
"salaire": np.random.randint(1200, 8000, n), # salaire mensuel simulé
"abonnement": np.random.choice(["Basique", "Standard", "Premium"], n), # type d'offre
"anciennete": np.random.randint(0, 15, n), # ancienneté en années
"consommation": np.random.randint(0, 100, n) # score d'usage du service, sur 100
})
# La TARGET (colonne à prédire) : churn.
# Règle volontairement arbitraire : un client peu actif (consommation < 30)
# ET récent (ancienneté < 2 ans) est considéré « à risque de départ ».
data["churn"] = ((data["consommation"] < 30) & (data["anciennete"] < 2)).astype(int)
# Sauvegarde dans un fichier CSV, sur le disque
# ATTENTION : ce fichier n'est protégé par aucun système de version à ce stade.
data.to_csv("churn_data.csv", index=False)
# Deux affichages de contrôle
print(data.head())
print(f"Taux de churn : {data['churn'].mean():.1%}")