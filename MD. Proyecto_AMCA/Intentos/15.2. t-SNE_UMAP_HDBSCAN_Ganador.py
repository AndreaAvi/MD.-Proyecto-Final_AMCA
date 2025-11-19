# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT t-SNE_UMAP_HDBSCAN (Parámetros ganadores).
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el análisis t-SNE con UMAP y HDBSCAN con parámetros ganadores.
# Silhouette: 0.97792
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

print("--- PIPELINE: t-SNE -> UMAP -> HDBSCAN ---")

# 1. Cargar y Estandarizar
df = pd.read_csv("Muestra/muestra4s.csv")
X = df.drop(columns=["id"]).values
X_scaled = StandardScaler().fit_transform(X)

# 2. t-SNE (Pre-procesamiento)
tsne = TSNE(
    n_components=2,
    perplexity=30,
    max_iter=1000,
    random_state=42
)
X_tsne = tsne.fit_transform(X_scaled)
print("Paso 1: t-SNE completado")

# 3. UMAP (Expansión)
reducer = umap.UMAP(
    n_components=10,
    n_neighbors=38,
    min_dist=0.001,
    metric='correlation',
    random_state=42
)
X_umap = reducer.fit_transform(X_tsne)
print("Paso 2: UMAP completado")

# 4. HDBSCAN (Clustering)
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=17,
    min_samples=20
)
labels = clusterer.fit_predict(X_umap)
print("Paso 3: HDBSCAN completado")

# 5. Evaluar
mask = labels != -1
n_clusters = len(set(labels[mask]))
n_noise = list(labels).count(-1)

if n_clusters > 1:
    score = silhouette_score(X_umap[mask], labels[mask])
    print(f"\n--- RESULTADO FINAL ---")
    print(f"Silhouette Score: {score:.5f}")
    print(f"Clústeres encontrados: {n_clusters}")
    print(f"Puntos de ruido: {n_noise}")
    print(f"Clusters únicos: {sorted(set(labels[mask]))}")
else:
    score = -1
    print("\nNo se encontraron suficientes clústeres")

# 6. Gráfica
pca_viz = PCA(n_components=2, random_state=42)
X_viz = pca_viz.fit_transform(X_umap)

sns.set(style="whitegrid")
plt.figure(figsize=(10, 8))

plt.rcParams['axes.edgecolor'] = '#D87093'
plt.rcParams['axes.linewidth'] = 1.5

clustered = labels >= 0
plt.scatter(X_viz[~clustered, 0], X_viz[~clustered, 1],
            c='#E8E8E8', s=10, alpha=0.5, label='Ruido', edgecolors='#D3D3D3')

n_clusters_actual = len(set(labels[clustered]))
if n_clusters_actual <= 10:
    # Para pocos clusters, usar colores muy distintos
    cluster_colors = ['#4A0E4E', '#8B008B', '#C71585', '#FF1493', '#FF69B4', 
                     '#FFB6C1', '#FFC0CB', '#FF91A4', '#DB7093', '#BA55D3']
else:
    # Para muchos clusters, usar un gradiente
    from matplotlib.colors import LinearSegmentedColormap
    colors = ['#2E0854', '#4A0E4E', '#8B008B', '#C71585', '#FF1493', 
              '#FF69B4', '#FFB6C1', '#FFC0CB', '#FFE4E1']
    cmap = LinearSegmentedColormap.from_list('custom_pink', colors, N=n_clusters_actual)
    cluster_colors = [cmap(i/n_clusters_actual) for i in range(n_clusters_actual)]

unique_labels = sorted(set(labels[clustered]))
for idx, label in enumerate(unique_labels):
    mask_cluster = labels == label
    if n_clusters_actual <= 10:
        color = cluster_colors[idx % len(cluster_colors)]
    else:
        color = cluster_colors[idx]
    plt.scatter(X_viz[mask_cluster, 0], X_viz[mask_cluster, 1], 
                c=[color], s=50, 
                edgecolor='white', linewidth=0.5, alpha=0.9,
                label=f'Cluster {label}')

plt.title(f"Pipeline t-SNE+UMAP+HDBSCAN (Score: {score:.5f})", 
          fontsize=14, fontweight='bold', color='#D87093')
plt.xlabel("Proyección Visual 1", color='#D87093', fontweight='bold')
plt.ylabel("Proyección Visual 2", color='#D87093', fontweight='bold')
plt.tick_params(colors='#D87093')

plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True, fancybox=True, shadow=True)
plt.grid(True, alpha=0.3, color='#D87093', linestyle='--', linewidth=0.5)

plt.savefig('3. grafico_mejor_t-sne_umap_hbdscan.png', dpi=300, bbox_inches='tight', facecolor='white')
print("\n¡Gráfico guardado como '3. grafico_mejor_t-sne_umap_hbdscan.png'!")
plt.show()