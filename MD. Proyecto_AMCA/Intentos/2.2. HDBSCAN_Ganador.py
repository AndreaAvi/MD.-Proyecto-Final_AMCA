# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT HDBSCAN (Ganador).
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis HDBSCAN con parámetros ganadores.
# Silhouette: 0.53097
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- VISUALIZACIÓN: MEJOR HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# 2. Ejecutar HDBSCAN con los mejores parámetros
clusterer = hdbscan.HDBSCAN(min_cluster_size=3, min_samples=None)
labels = clusterer.fit_predict(X_scaled)

# 3. Calcular Silhouette Score
mask = labels != -1
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)

if mask.sum() > 0 and len(set(labels[mask])) > 1:
    score = silhouette_score(X_scaled[mask], labels[mask])
    print(f"Silhouette Score: {score:.5f}")
    print(f"Grupos encontrados: {n_clusters}")
    print(f"Puntos de ruido: {n_noise}")
else:
    score = -1
    print("No se encontraron suficientes clústeres")

# 4. Graficar
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
df_plot = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
df_plot['Cluster'] = labels
sns.set(style="whitegrid")
plt.figure(figsize=(10, 8))
plt.rcParams['axes.edgecolor'] = '#D87093'
plt.rcParams['axes.linewidth'] = 1.5
ruido = df_plot[df_plot['Cluster'] == -1]
plt.scatter(ruido['PC1'], ruido['PC2'], c='#E8E8E8', s=30, label='Ruido', alpha=0.6, edgecolors='#D3D3D3')
grupos = df_plot[df_plot['Cluster'] != -1]
scatter = plt.scatter(grupos['PC1'], grupos['PC2'], c=grupos['Cluster'], 
                      cmap='RdPu', s=60, edgecolors='white', alpha=0.9, linewidth=0.5)
plt.title(f'HDBSCAN (min_cluster_size=3)\nSilhouette Score: {score:.5f}', 
          fontsize=14, fontweight='bold', color='#D87093')
plt.xlabel('Componente Principal 1', color='#D87093', fontweight='bold')
plt.ylabel('Componente Principal 2', color='#D87093', fontweight='bold')
plt.tick_params(colors='#D87093')
cbar = plt.colorbar(scatter, label='Etiqueta de Grupo')
cbar.set_label('Etiqueta de Grupo', color='#D87093', fontweight='bold')
cbar.ax.tick_params(colors='#D87093')
plt.legend(loc='best', frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, color='#D87093', linestyle='--', linewidth=0.5)

plt.savefig('1. grafico_mejor_hdbscan.png', dpi=300, bbox_inches='tight', facecolor='white')
print("\n¡Gráfico guardado como '1. grafico_mejor_hdbscan.png'!")
plt.show()