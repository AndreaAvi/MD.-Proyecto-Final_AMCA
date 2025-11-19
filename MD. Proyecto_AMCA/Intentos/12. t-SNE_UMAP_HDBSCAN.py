# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT t-SNE_UMAP_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis t-SNE con UMAP y HDBSCAN con Grid Search.
# Mejor Silhouette: 0.97921
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: t-SNE -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# t-SNE
tsne_perplexities = [30, 50]

# UMAP
umap_dims = [2, 10]
umap_neighbors = [15, 30]
umap_dists = [0.0, 0.1]
umap_metrics = ['euclidean', 'correlation']

# HDBSCAN
hdb_sizes = [5, 15]
hdb_samples = [5, 15]

best_score = -1
best_params = {}

total_combos = (len(tsne_perplexities) * len(umap_dims) * len(umap_neighbors) * 
                len(umap_dists) * len(umap_metrics) * len(hdb_sizes) * len(hdb_samples))
print(f"Probando {total_combos} combinaciones... (Esto puede tardar varios minutos)")

for perp in tsne_perplexities:
    
    try:
        # Paso 1: t-SNE
        print(f"\nGenerando t-SNE con perplexity={perp}...")
        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            max_iter=1000,
            random_state=42
        )
        X_tsne = tsne.fit_transform(X_scaled)
        
        for n_dim in umap_dims:
            for nn in umap_neighbors:
                for md in umap_dists:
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
                            X_umap = reducer.fit_transform(X_tsne)
                            
                            for min_sz in hdb_sizes:
                                for min_sam in hdb_samples:
                                    
                                    try:
                                        # Paso 3: HDBSCAN
                                        clusterer = hdbscan.HDBSCAN(
                                            min_cluster_size=min_sz,
                                            min_samples=min_sam
                                        )
                                        labels = clusterer.fit_predict(X_umap)
                                        
                                        # Evaluar
                                        mask = labels != -1
                                        n_clusters = len(set(labels[mask]))
                                        
                                        if n_clusters > 1:
                                            score = silhouette_score(X_umap[mask], labels[mask])
                                            
                                            if score > best_score:
                                                best_score = score
                                                best_params = {
                                                    'tsne_perp': perp,
                                                    'umap_dim': n_dim,
                                                    'umap_nn': nn,
                                                    'umap_md': md,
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

print("\n--- GANADOR t-SNE + UMAP + HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")