# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT IF_PCA_UMAP_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis PCA con UMAP y HDBSCAN con IF con los parámetros ganadores.
# Silhouette: 0.97626
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- PIPELINE: ISOLATION FOREST -> PCA -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)
n_orig = len(X_scaled)

# 2. Isolation Forest (Limpieza)
contamination = 0.01
iso = IsolationForest(contamination=contamination, random_state=42)
outliers = iso.fit_predict(X_scaled)
X_clean = X_scaled[outliers != -1]
print(f"Paso 1: Isolation Forest - Eliminados {n_orig - len(X_clean)} puntos")

# 3. PCA (Compresión)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_clean)
print("Paso 2: PCA completado")

# 4. UMAP (Expansión)
reducer = umap.UMAP(
    n_components=10,
    n_neighbors=50,
    min_dist=0.0,
    metric='correlation',
    random_state=42
)
X_umap = reducer.fit_transform(X_pca)
print("Paso 3: UMAP completado")

# 5. HDBSCAN (Clustering)
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=5,
    min_samples=5
)
labels = clusterer.fit_predict(X_umap)
print("Paso 4: HDBSCAN completado")

# 6. Evaluar
mask = labels != -1
n_clusters = len(set(labels[mask]))
n_noise = list(labels).count(-1)

score = silhouette_score(X_umap[mask], labels[mask])
print(f"\n--- RESULTADO FINAL ---")
print(f"Silhouette Score: {score:.5f}")
print(f"Clústeres encontrados: {n_clusters}")
print(f"Ruido adicional (HDBSCAN): {n_noise}")

