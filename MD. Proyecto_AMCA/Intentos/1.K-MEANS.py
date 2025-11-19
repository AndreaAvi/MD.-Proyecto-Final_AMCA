# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT K-MEANS.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis K-MEANS con Grid Search.
# Mejor silhouette: 0.35544
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: K-MEANS ---")

# 1. Cargar y Estandarizar (Estándar).
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
kmeans_k = [3, 4, 5, 15]
kmeans_init = ['k-means++', 'random']
kmeans_n_init = [10, 20, 50]
kmeans_algorithm = ['lloyd', 'elkan']

best_score = -1
best_params = {}

total_combos = len(kmeans_k) * len(kmeans_init) * len(kmeans_n_init) * len(kmeans_algorithm)
print(f"Probando {total_combos} combinaciones...")

for k in kmeans_k:
    for init_mode in kmeans_init:
        for n_in in kmeans_n_init:
            for alg in kmeans_algorithm:
                
                try:
                    # K-Means
                    kmeans = KMeans(
                        n_clusters=k,
                        init=init_mode,
                        n_init=n_in,
                        algorithm=alg,
                        random_state=42
                    )
                    labels = kmeans.fit_predict(X_scaled)
                    
                    # Evaluar
                    score = silhouette_score(X_scaled, labels)
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'k': k,
                            'init': init_mode,
                            'n_init': n_in,
                            'algorithm': alg
                        }
                        print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
                except:
                    continue

print("\n--- GANADOR K-MEANS ---")
print(f"Mejor Score: {best_score:.5f}")

print(f"Mejores Parámetros: {best_params}")
