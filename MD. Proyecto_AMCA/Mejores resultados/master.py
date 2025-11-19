# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT MAESTRO (EDA + GANADOR (PCA_UMAP_HDBSCAN))
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el EDA y el Modelo Ganador (Silhouette: 0.98362).
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap
import hdbscan
import warnings
import os
import sys
import io
import stemgraphic

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")


# 1. CLASE PARA ANÁLISIS EXPLORATORIO DE DATOS (EDA)

class EDAAnalisis:
    def __init__(self, file_path):
        self.configurar_estilo()
        
        try:
            self.df = pd.read_csv(file_path)
            print(f"\n[EDA] Archivo '{file_path}' cargado exitosamente.")
            print(f"Dataset: {self.df.shape[0]} filas y {self.df.shape[1]} columnas.\n")
            self.numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
            self.numeric_cols = [c for c in self.numeric_cols if c.lower() != 'id']
        except FileNotFoundError:
            print(f"Archivo '{file_path}' no encontrado.")
            self.df = None
        except Exception as e:
            print(f"Error: {e}")
            self.df = None

    def configurar_estilo(self):
        """Configura el tema visual."""
        sns.set_theme(style="whitegrid")
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 16
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['axes.edgecolor'] = '#D87093'
        plt.rcParams['axes.linewidth'] = 1.5

    def mostrar_tabla_inicial(self, n=5):
        if self.df is None: return
        print(f"--- Primeras {n} filas ---")
        print(self.df.head(n))
        print(f"\n--- Últimas {n} filas ---")
        print(self.df.tail(n))

    def resumen_cinco_numeros(self, column):
        print(f"\n--- Resumen de Cinco Números: '{column}' ---")
        summary = self.df[column].describe()
        print(f"Mínimo: {summary['min']:.4f}")
        print(f"Q1: {summary['25%']:.4f}")
        print(f"Mediana: {summary['50%']:.4f}")
        print(f"Q3: {summary['75%']:.4f}")
        print(f"Máximo: {summary['max']:.4f}")

    def box_plot(self, column):
        if self.df is None or column not in self.numeric_cols: return
        print(f"\n--- Diagrama de Caja: '{column}' ---")
        
        plt.figure(figsize=(10, 6))
        ax = sns.boxplot(
            x=self.df[column],
            width=0.5,
            color="#FFD1DC",
            showfliers=False,
            boxprops=dict(edgecolor="#D87093", linewidth=1.5),
            whiskerprops=dict(color="#D87093", linewidth=1.5),
            capprops=dict(color="#D87093", linewidth=1.5),
            medianprops=dict(color="white", linewidth=2)
        )
        sns.stripplot(x=self.df[column], color="#D87093", alpha=0.6, size=6, jitter=0.2)
        
        plt.title(f'Distribución de {column}', fontweight='bold', color="#D87093")
        plt.xlabel(column, color="#D87093", fontweight='bold')
        sns.despine(left=True, bottom=True)
        plt.show()

    def detectar_outliers(self, column):
        if self.df is None or column not in self.numeric_cols: return
        print(f"\n--- Detección de Outliers: '{column}' ---")
        Q1, Q3 = self.df[column].quantile(0.25), self.df[column].quantile(0.75)
        IQR = Q3 - Q1
        lim_inf, lim_sup = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        outliers = self.df[(self.df[column] < lim_inf) | (self.df[column] > lim_sup)]

        if outliers.empty:
            print(f"No se encontraron outliers.")
        else:
            print(f"Encontrados {len(outliers)} outliers:")
            print(outliers.head())
        print(f"Límites: < {lim_inf:.4f} o > {lim_sup:.4f}")

    def grafico_tallo_y_hojas(self, column):
        if self.df is None or column not in self.numeric_cols or stemgraphic is None:
            return

        print(f"\n--- Gráfico de Tallo y Hojas: '{column}' ---")
        fig, ax = stemgraphic.stem_graphic(self.df[column], display=50)
        fig.set_size_inches(14, 8)
        plt.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.05)
        
        ax.set_axis_off()
        for txt in ax.texts:
            txt.set_color("#D87093")
            txt.set_fontfamily('monospace')
            if txt.get_fontsize() < 10:
                txt.set_fontsize(10)

        plt.title(f'Tallo y Hojas: {column}', fontweight='bold', color="#D87093", fontsize=16)
        plt.show()

    def matriz_dispersion(self):
        if self.df is None or len(self.numeric_cols) < 2: return
        print("\n--- Matriz de Diagramas de Dispersión ---")
        cols_to_plot = [col for col in self.numeric_cols if col.lower() != 'id']
        
        if not cols_to_plot: return
            
        g = sns.pairplot(
            self.df[cols_to_plot],
            diag_kind='kde',
            plot_kws={'alpha': 0.6, 'color': '#D87093', 'edgecolor': 'white', 'linewidth': 0.5, 's': 50},
            diag_kws={'fill': True, 'color': '#FFD1DC', 'linewidth': 1.5}
        )
        
        g.fig.suptitle("Matriz de Dispersión", y=1.02, fontweight='bold', fontsize=18, color="#D87093")
        plt.show()

    def mapa_calor(self):
        if self.df is None or len(self.numeric_cols) < 2: return
        print("\n--- Mapa de Calor de Correlaciones ---")
        
        corr = self.df[self.numeric_cols].corr()
        plt.figure(figsize=(10, 8))
        
        sns.heatmap(
            corr,
            cmap="RdPu",
            vmax=1, vmin=-1,
            center=0,
            annot=True,
            fmt=".2f",
            linewidths=1,
            linecolor='white',
            square=True,
            cbar_kws={"shrink": .75}
        )
        
        plt.title('Mapa de Calor de Correlaciones', fontweight='bold', color="#D87093", fontsize=16)
        plt.xticks(rotation=45, ha='right', color="#D87093")
        plt.yticks(color="#D87093")
        plt.show()

    def ejecutar_todo(self):
        if self.df is not None:
            print("--- Análisis Exploratorio ---")
            self.mostrar_tabla_inicial()
            
            for columna in self.numeric_cols:
                if columna.lower() != 'id':
                    print(f"\nAnalizando: {columna.upper()}")
                    self.resumen_cinco_numeros(columna)
                    self.box_plot(columna)
                    self.grafico_tallo_y_hojas(columna)
                    self.detectar_outliers(columna)

            self.matriz_dispersion()
            self.mapa_calor()
            print("\n--- Análisis EDA Finalizado ---")


# 2. FUNCIÓN PARA EL MODELO GANADOR (PCA - UMAP - HDBSCAN)

def ejecutar_modelo_ganador(file_path):
    print("\n" + "="*60)
    print("--- PIPELINE GANADOR: PCA -> UMAP -> HDBSCAN ---")
    print("="*60)

    # 1. Cargar y Estandarizar
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: No se encuentra '{file_path}'.")
        return

    X = df.drop(columns=["id"], errors='ignore').values
    X_scaled = StandardScaler().fit_transform(X)
    print(f"Datos cargados y estandarizados. Dimensiones: {X_scaled.shape}")

    # 2. PCA (Compresión)
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print("PCA completado (4D -> 2D)")

    # 3. UMAP (Expansión)
    reducer = umap.UMAP(
        n_components=10,
        n_neighbors=50,
        min_dist=0.0,
        metric='correlation',
        random_state=42
    )
    X_umap = reducer.fit_transform(X_pca)
    print("UMAP completado (2D -> 10D)")

    # 4. HDBSCAN (Clustering)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=5, min_samples=5)
    labels = clusterer.fit_predict(X_umap)
    print("HDBSCAN completado")

    # 5. Evaluar
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    n_noise = list(labels).count(-1)

    score = silhouette_score(X_umap[mask], labels[mask])
    print(f"\n--- RESULTADO FINAL ---")
    print(f"Silhouette Score: {score:.5f}")
    print(f"Clústeres encontrados: {n_clusters}")
    print(f"Puntos de ruido: {n_noise}")

    # 6. Gráfica
    pca_viz = PCA(n_components=2, random_state=42)
    X_viz = pca_viz.fit_transform(X_umap)

    plt.figure(figsize=(10, 8))
    
    plt.rcParams['axes.edgecolor'] = '#D87093'
    plt.rcParams['axes.linewidth'] = 1.5
    
    clustered = labels >= 0
    plt.scatter(X_viz[~clustered, 0], X_viz[~clustered, 1], 
                c='#E8E8E8', s=10, alpha=0.5, label='Ruido', edgecolors='#D3D3D3')
    
    n_clusters_actual = len(set(labels[clustered]))
    if n_clusters_actual <= 10:
        cluster_colors = ['#4A0E4E', '#8B008B', '#C71585', '#FF1493', '#FF69B4', 
                         '#FFB6C1', '#FFC0CB', '#FF91A4', '#DB7093', '#BA55D3']
    else:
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

    plt.title(f"Distribución de Clústeres (Score: {score:.5f})", 
              fontsize=14, fontweight='bold', color='#D87093')
    plt.xlabel("Proyección Visual 1", color='#D87093', fontweight='bold')
    plt.ylabel("Proyección Visual 2", color='#D87093', fontweight='bold')
    plt.tick_params(colors='#D87093')
    
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=True, fancybox=True, shadow=True)
    plt.grid(True, alpha=0.3, color='#D87093', linestyle='--', linewidth=0.5)
    plt.show()


# 3. EJECUCIÓN MAIN

if __name__ == "__main__":
    FILE_PATH = "Muestra/muestra4s.csv"

    # 1. Ejecutar EDA
    eda = EDAAnalisis(FILE_PATH)
    eda.ejecutar_todo()
    
    # 2. Ejecutar Modelo Ganador (PCA - UMAP - HDBSCAN)
    ejecutar_modelo_ganador(FILE_PATH)
    
    print("\nScript Maestro Finalizado.")