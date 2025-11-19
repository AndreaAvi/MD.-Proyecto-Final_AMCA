# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT UMAP_HDBSCAN_IF.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis UMAP con HDBSCAN y IF con parámetros ganadores.
# Silhouette: 0.70453
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- PIPELINE: ISOLATION FOREST -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)
n_original = len(X_scaled)

print(f"Puntos originales: {n_original}")

# 2. Isolation Forest (Pre-limpieza)
contamination = 0.02
iso = IsolationForest(contamination=contamination, random_state=42)
preds_iso = iso.fit_predict(X_scaled)

X_clean = X_scaled[preds_iso != -1]
n_clean = len(X_clean)
print(f"Puntos después de IF: {n_clean} (Eliminados: {n_original - n_clean})")

# 3. UMAP (Reducción sobre datos limpios)
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=3,
    min_dist=0.0,
    metric='euclidean',
    random_state=42
)
X_umap = reducer.fit_transform(X_clean)

# 4. HDBSCAN (Clustering sobre proyección UMAP)
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=5,
    min_samples=3
)
labels = clusterer.fit_predict(X_umap)

# 5. Evaluar
mask = labels != -1
n_clusters = len(set(labels[mask]))
n_noise = list(labels).count(-1)

score = silhouette_score(X_umap[mask], labels[mask])
print(f"\n--- RESULTADO FINAL ---")
print(f"Silhouette Score: {score:.5f}")
print(f"Clústeres encontrados: {n_clusters}")
print(f"Ruido adicional (HDBSCAN): {n_noise}")
