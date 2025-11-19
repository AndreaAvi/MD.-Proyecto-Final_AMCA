# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT PCA_UMAP_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis PCA con UMAP y HDBSCAN con Grid Search.
# Mejor Silhouette: 0.98362 (!!!)
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: PCA -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# PCA
pca_comps = [2, 3, 4]

# UMAP
umap_dims = [2, 5, 10]          
umap_neighbors = [5, 15, 30, 50]
umap_dists = [0.0, 0.1]
umap_metrics = ['euclidean', 'correlation'] # ¡La clave!

# HDBSCAN
hdb_sizes = [5, 15, 30]
hdb_samples = [5, 15]

best_score = -1
best_params = {}

total_combos = len(pca_comps) * len(umap_dims) * len(umap_neighbors) * len(umap_dists) * len(umap_metrics) * len(hdb_sizes) * len(hdb_samples)
print(f"Probando {total_combos} combinaciones...")

for n_pca in pca_comps:
    # Paso 1: PCA
    pca = PCA(n_components=n_pca, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    for n_dim in umap_dims:
        for nn in umap_neighbors:
            for md in umap_dists:
                for met in umap_metrics:
                    
                    try:
                        # Paso 2: UMAP
                        reducer = umap.UMAP(n_components=n_dim, n_neighbors=nn, min_dist=md, metric=met, random_state=42)
                        X_umap = reducer.fit_transform(X_pca)
                        
                        for min_sz in hdb_sizes:
                            for min_sam in hdb_samples:
                                # Paso 3: HDBSCAN
                                clusterer = hdbscan.HDBSCAN(min_cluster_size=min_sz, min_samples=min_sam)
                                labels = clusterer.fit_predict(X_umap)
                                
                                # Evaluar
                                mask = labels != -1
                                if len(set(labels[mask])) > 1:
                                    score = silhouette_score(X_umap[mask], labels[mask])
                                    
                                    if score > best_score:
                                        best_score = score
                                        best_params = {
                                            'pca_n': n_pca,
                                            'umap_n': n_dim, 'umap_nn': nn, 'umap_md': md, 'umap_met': met,
                                            'hdb_sz': min_sz, 'hdb_sam': min_sam
                                        }
                                        print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
                    except:
                        continue

print("\n--- GANADOR PCA+UMAP+HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")