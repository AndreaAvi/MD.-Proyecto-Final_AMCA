# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT ICA_UMAP_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis ICA con UMAP y HDBSCAN con Grid Search.
# Mejor Silhouette: 0.66970
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: ICA -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# ICA
ica_components = [2, 4]

# UMAP
umap_neighbors = [15, 30, 38, 50]
umap_dists = [0.0, 0.001, 0.1]
umap_dims = [2, 10]
umap_metrics = ['correlation', 'euclidean']

# HDBSCAN
hdb_sizes = [5, 10, 17, 20]
hdb_samples = [5, 10, 20]

# Restricción
target_k = [3, 4, 5, 15]

best_score = -1
best_params = {}
results = []

total_combos = (len(ica_components) * len(umap_neighbors) * len(umap_dists) * 
                len(umap_dims) * len(umap_metrics) * len(hdb_sizes) * len(hdb_samples))
print(f"Probando {total_combos} combinaciones... (Esto puede tardar varios minutos)")

for n_ica in ica_components:
    
    try:
        # Paso 1: ICA
        print(f"\nCalculando ICA con {n_ica} componentes...")
        ica = FastICA(
            n_components=n_ica,
            random_state=42,
            max_iter=1000,
            whiten='unit-variance'
        )
        X_ica = ica.fit_transform(X_scaled)
        
        for nn in umap_neighbors:
            for md in umap_dists:
                for n_dim in umap_dims:
                    for met in umap_metrics:
                        
                        try:
                            # Paso 2: UMAP
                            reducer = umap.UMAP(
                                n_components=n_dim,
                                n_neighbors=nn,
                                min_dist=md,
                                metric=met,
                                random_state=42
                            )
                            X_umap = reducer.fit_transform(X_ica)
                            
                            for min_sz in hdb_sizes:
                                for min_sam in hdb_samples:
                                    
                                    try:
                                        # Paso 3: HDBSCAN
                                        clusterer = hdbscan.HDBSCAN(
                                            min_cluster_size=min_sz,
                                            min_samples=min_sam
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
                                                    'ica_comps': n_ica,
                                                    'umap_nn': nn,
                                                    'umap_md': md,
                                                    'umap_dim': n_dim,
                                                    'umap_met': met,
                                                    'hdb_sz': min_sz,
                                                    'hdb_sam': min_sam
                                                })
                                                
                                                if score > best_score:
                                                    best_score = score
                                                    best_params = {
                                                        'k': n_clusters,
                                                        'ica_comps': n_ica,
                                                        'umap_nn': nn,
                                                        'umap_md': md,
                                                        'umap_dim': n_dim,
                                                        'umap_met': met,
                                                        'hdb_sz': min_sz,
                                                        'hdb_sam': min_sam
                                                    }
                                                    print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
                                    except:
                                        continue
                        except:
                            continue
    except:
        continue

print("\n--- GANADOR ICA + UMAP + HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")
