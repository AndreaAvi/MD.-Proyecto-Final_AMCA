# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT UMAP_KMEANS_IF.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis UMAP con KMEANS y IF con Grid Search.
# Mejor silhouette: 0.63334
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
import umap
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: ISOLATION FOREST -> UMAP -> K-MEANS ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# Isolation Forest
iso_contamination = [0.01, 0.02, 0.03]

# UMAP
umap_neighbors = [5, 15, 30]
umap_dists = [0.01, 0.1]

# K-Means
kmeans_k = [3, 4, 5]

best_score = -1
best_params = {}

total_combos = len(iso_contamination) * len(umap_neighbors) * len(umap_dists) * len(kmeans_k)
print(f"Probando {total_combos} combinaciones...")

for cont in iso_contamination:
    # Paso 1: Filtrado de Ruido
    iso = IsolationForest(contamination=cont, random_state=42)
    preds = iso.fit_predict(X_scaled)
    X_clean = X_scaled[preds != -1]
    
    for nn in umap_neighbors:
        for md in umap_dists:
            
            try:
                # Paso 2: UMAP
                reducer = umap.UMAP(n_components=2, n_neighbors=nn, min_dist=md, random_state=42)
                X_umap = reducer.fit_transform(X_clean)
                
                for k in kmeans_k:
                    # Paso 3: K-Means
                    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
                    labels = kmeans.fit_predict(X_umap)
                    
                    # Evaluar
                    score = silhouette_score(X_umap, labels)
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'iso_cont': cont,
                            'umap_nn': nn,
                            'umap_md': md,
                            'k': k
                        }
                        print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
            except:
                continue

print("\n--- GANADOR ISOLATION FOREST + UMAP + K-MEANS ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")