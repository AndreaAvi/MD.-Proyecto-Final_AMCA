# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT UMAP_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis UMAP con HDBSCAN con Grid Search.
# Mejor silhouette: 0.71714
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# UMAP
umap_neighbors = [3, 5, 10, 15, 30]
umap_dists = [0.0, 0.1]

# HDBSCAN
hdb_sizes = [3, 5, 10, 15, 20]
hdb_samples = [1, 3, 5]

# Restricción
target_k = [3, 4, 5, 15]

best_score = -1
best_params = {}
results = []

total_combos = len(umap_neighbors) * len(umap_dists) * len(hdb_sizes) * len(hdb_samples)
print(f"Probando {total_combos} combinaciones...")

for nn in umap_neighbors:
    for md in umap_dists:
        
        try:
            # Paso 1: UMAP
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=nn,
                min_dist=md,
                metric='euclidean',
                random_state=42
            )
            X_umap = reducer.fit_transform(X_scaled)
            
            for min_sz in hdb_sizes:
                for min_sam in hdb_samples:
                    
                    # Paso 2: HDBSCAN
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=min_sz,
                        min_samples=min_sam,
                        gen_min_span_tree=True
                    )
                    labels = clusterer.fit_predict(X_umap)
                    
                    # Contar clusters (ignorando ruido -1)
                    unique_labels = set(labels)
                    if -1 in unique_labels:
                        unique_labels.remove(-1)
                    n_clusters = len(unique_labels)
                    
                    # Solo evaluar si cae en grupos objetivo
                    if n_clusters in target_k:
                        # Evaluar
                        mask = labels != -1
                        if n_clusters > 1 and np.sum(mask) > n_clusters:
                            score = silhouette_score(X_umap[mask], labels[mask])
                            
                            # Guardar resultado
                            results.append({
                                'k': n_clusters,
                                'score': score,
                                'umap_nn': nn,
                                'umap_md': md,
                                'hdb_sz': min_sz,
                                'hdb_sam': min_sam
                            })
                            
                            if score > best_score:
                                best_score = score
                                best_params = {
                                    'k': n_clusters,
                                    'umap_nn': nn,
                                    'umap_md': md,
                                    'hdb_sz': min_sz,
                                    'hdb_sam': min_sam
                                }
                                print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
        except:
            continue

print("\n--- GANADOR UMAP + HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")
