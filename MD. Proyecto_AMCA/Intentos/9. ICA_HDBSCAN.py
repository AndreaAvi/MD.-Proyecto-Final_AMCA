# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT ICA_HDBSCAN.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis ICA con HDBSCAN con Grid Search.
# Mejor Silhouette: 0.52139
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FastICA
from sklearn.metrics import silhouette_score
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- GRID SEARCH: ICA -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# --- PARÁMETROS A PROBAR ---
# ICA
ica_components = [2, 3]

# HDBSCAN
hdb_sizes = [3, 4, 5, 10, 15, 20]
hdb_samples = [1, 3, 5, 10]

# Restricción
target_k = [3, 4, 5, 15]

best_score = -1
best_params = {}
results = []

total_combos = len(ica_components) * len(hdb_sizes) * len(hdb_samples)
print(f"Probando {total_combos} combinaciones... (Esto puede tardar unos minutos)")

for n_comp in ica_components:
    
    if n_comp > X_scaled.shape[1]:
        continue
    
    try:
        # Paso 1: ICA
        print(f"\nCalculando ICA con {n_comp} componentes...")
        ica = FastICA(
            n_components=n_comp,
            random_state=42,
            whiten='unit-variance',
            max_iter=1000
        )
        X_ica = ica.fit_transform(X_scaled)
        
        for min_sz in hdb_sizes:
            for min_sam in hdb_samples:
                
                try:
                    # Paso 2: HDBSCAN
                    clusterer = hdbscan.HDBSCAN(
                        min_cluster_size=min_sz,
                        min_samples=min_sam
                    )
                    labels = clusterer.fit_predict(X_ica)
                    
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
                            score = silhouette_score(X_ica[mask], labels[mask])
                            
                            # Guardar resultado
                            results.append({
                                'k': n_clusters,
                                'score': score,
                                'ica_comps': n_comp,
                                'hdb_sz': min_sz,
                                'hdb_sam': min_sam
                            })
                            
                            if score > best_score:
                                best_score = score
                                best_params = {
                                    'k': n_clusters,
                                    'ica_comps': n_comp,
                                    'hdb_sz': min_sz,
                                    'hdb_sam': min_sam
                                }
                                print(f"¡NUEVO RÉCORD! Score: {score:.5f} | Params: {best_params}")
                except:
                    continue
    except:
        continue

print("\n--- GANADOR ICA + HDBSCAN ---")
print(f"Mejor Score: {best_score:.5f}")
print(f"Mejores Parámetros: {best_params}")
