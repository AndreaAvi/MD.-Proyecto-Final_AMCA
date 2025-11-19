# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis HDBSCAN con Grid Search.
# Mejor silhouette: 0.53097
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
hdb_sizes = [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
hdb_samples = [None, 1, 2, 3, 5, 10]
target_k = [3, 4, 5, 15]

best_score = -1
best_params = {}

total_combos = len(hdb_sizes) * len(hdb_samples)
print(f"Probando {total_combos} combinaciones...")

for min_sz in hdb_sizes:
    for min_sam in hdb_samples:
        
        try:
            # HDBSCAN
            clusterer = hdbscan.HDBSCAN(
                min_cluster_size=min_sz,
                min_samples=min_sam,
                gen_min_span_tree=True
            )
            labels = clusterer.fit_predict(X_scaled)
            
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
                    score = silhouette_score(X_scaled[mask], labels[mask])
                    
                    if score > best_score:
                        best_score = score
                        best_params = {
                            'k': n_clusters,
                            'hdb_sz': min_sz,
                            'hdb_sam': min_sam
                        }
                        print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
        except:
            continue

print("\n--- GANADOR HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")