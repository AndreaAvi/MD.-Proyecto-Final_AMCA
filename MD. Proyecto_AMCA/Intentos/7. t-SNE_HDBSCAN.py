# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT t-SNE_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis t-SNE con HDBSCAN con Grid Search.
# Mejor silhouette: 0.50774
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: t-SNE -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
tsne_perplexities = [15, 30, 50, 100]

# HDBSCAN
hdb_sizes = [3, 5, 10, 15, 20]
hdb_samples = [1, 3, 5]

# Restricción
target_k = [3, 4, 5, 15]

best_score = -1
best_params = {}
results = []

total_combos = len(tsne_perplexities) * len(hdb_sizes) * len(hdb_samples)
print(f"Probando {total_combos} combinaciones... (Esto puede tardar unos minutos)")

for perp in tsne_perplexities:
    
    try:
        # Paso 1: t-SNE (una vez por perplexity)
        print(f"\nGenerando t-SNE con perplexity={perp}...")
        tsne = TSNE(
            n_components=2,
            perplexity=perp,
            max_iter=1000,
            random_state=42
        )
        X_tsne = tsne.fit_transform(X_scaled)
        
        for min_sz in hdb_sizes:
            for min_sam in hdb_samples:
                
                try:
                    # Paso 2: HDBSCAN
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=min_sz,
                        min_samples=min_sam
                    )
                    labels = clusterer.fit_predict(X_tsne)
                    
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
                            score = silhouette_score(X_tsne[mask], labels[mask])
                            
                            # Guardar resultado
                            results.append({
                                'k': n_clusters,
                                'score': score,
                                'perplexity': perp,
                                'hdb_sz': min_sz,
                                'hdb_sam': min_sam
                            })
                            
                            if score > best_score:
                                best_score = score
                                best_params = {
                                    'k': n_clusters,
                                    'perplexity': perp,
                                    'hdb_sz': min_sz,
                                    'hdb_sam': min_sam
                                }
                                print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
                except:
                    continue
    except:
        continue

print("\n--- GANADOR t-SNE + HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")

