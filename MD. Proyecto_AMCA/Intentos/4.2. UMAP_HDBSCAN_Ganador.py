# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT UMAP_HDBSCAN (Ganador).
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis UMAP con HDBSCAN con parámetros ganadores.
# Silhouette: 0.71714
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- VISUALIZACIÓN: MEJOR UMAP + HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# 2. UMAP (Configuración Ganadora)
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=3,
    min_dist=0.0,
    metric='euclidean',
    random_state=42
)
X_umap = reducer.fit_transform(X_scaled)
print("UMAP completado.")

# 3. HDBSCAN (Configuración Ganadora)
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=10,
    min_samples=1
)
labels = clusterer.fit_predict(X_umap)
print("HDBSCAN completado.")

# 4. Calcular Silhouette Score
mask = labels != -1
n_clusters = len(set(labels[mask]))
n_noise = list(labels).count(-1)

if n_clusters > 1:
    score = silhouette_score(X_umap[mask], labels[mask])
    print(f"Silhouette Score: {score:.5f}")
    print(f"Total de Grupos: {n_clusters}")
    print(f"Ruido detectado: {n_noise}")
else:
    score = -1
    print("No se encontraron suficientes clústeres")

# 5. Generar Gráfica
sns.set(style="whitegrid")
plt.figure(figsize=(12, 10))
plt.rcParams['axes.edgecolor'] = '#D87093'
plt.rcParams['axes.linewidth'] = 1.5

ruido_mask = labels == -1
plt.scatter(X_umap[ruido_mask, 0], X_umap[ruido_mask, 1],
            c='#E8E8E8', s=20, label='Ruido', alpha=0.5, edgecolors='#D3D3D3')

cluster_mask = labels != -1
scatter = plt.scatter(X_umap[cluster_mask, 0], X_umap[cluster_mask, 1],
                      c=labels[cluster_mask], cmap='RdPu', s=40, edgecolor='white', linewidth=0.5, alpha=0.9)

plt.title(f"UMAP + HDBSCAN (Score: {score:.4f})\n{n_clusters} Grupos Encontrados", 
          fontsize=14, fontweight='bold', color='#D87093')
plt.xlabel("UMAP Dimensión 1", color='#D87093', fontweight='bold')
plt.ylabel("UMAP Dimensión 2", color='#D87093', fontweight='bold')
plt.tick_params(colors='#D87093')

cbar = plt.colorbar(scatter, label='ID de Grupo')
cbar.set_label('ID de Grupo', color='#D87093', fontweight='bold')
cbar.ax.tick_params(colors='#D87093')

plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, color='#D87093', linestyle='--', linewidth=0.5)

plt.savefig('2. grafico_mejor_umap_hdbscan.png', dpi=300, bbox_inches='tight', facecolor='white')
print("\n¡Gráfico guardado como '2. grafico_mejor_umap_hdbscan.png'!")
plt.show()