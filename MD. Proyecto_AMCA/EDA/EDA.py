# =============================================================================
# MINERÍA DE DATOS. PROYECTO: SCRIPT EDA.
# Autora: Andrea M. Cáceres Avitia
# Fecha: 19 Noviembre 2024
# Descripción: Script que ejecuta el EDA.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import stemgraphic
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")


class EDAAnalisis:
    def __init__(self, file_path):
        self.configurar_estilo()
        
        try:
            self.df = pd.read_csv(file_path)
            print(f"Archivo '{file_path}' cargado exitosamente.")
            print(f"Dataset: {self.df.shape[0]} filas y {self.df.shape[1]} columnas.\n")
            self.numeric_cols = self.df.select_dtypes(include=np.number).columns.tolist()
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
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['figure.titleweight'] = 'bold'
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
        print(f"Q1 (Cuartil Inferior): {summary['25%']:.4f}")
        print(f"Mediana: {summary['50%']:.4f}")
        print(f"Q3 (Cuartil Superior): {summary['75%']:.4f}")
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
        plt.tick_params(colors="#D87093")
        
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
            print(f"No se encontraron outliers en '{column}'.")
        else:
            print(f"Se encontraron {len(outliers)} outliers:")
            print(outliers.head())
        print(f"Límites para outliers: < {lim_inf:.4f} o > {lim_sup:.4f}")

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
        
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')

        plt.show()

    def matriz_dispersion(self):
        if self.df is None or len(self.numeric_cols) < 2: return
        print("\n--- Matriz de Diagramas de Dispersión ---")
        cols_to_plot = [col for col in self.numeric_cols if col.lower() != 'id']
        
        if not cols_to_plot:
            print("No hay columnas numéricas para graficar.")
            return
            
        g = sns.pairplot(
            self.df[cols_to_plot],
            diag_kind='kde',
            plot_kws={
                'alpha': 0.6,
                'color': '#D87093',
                'edgecolor': 'white',
                'linewidth': 0.5,
                's': 50
            },
            diag_kws={
                'fill': True,
                'color': '#FFD1DC',
                'linewidth': 1.5
            }
        )
        
        g.fig.suptitle("Matriz de Dispersión", y=1.02, fontweight='bold', fontsize=18, color="#D87093")
        
        for ax in g.axes.flatten():
            ax.set_xlabel(ax.get_xlabel(), color="#D87093")
            ax.set_ylabel(ax.get_ylabel(), color="#D87093")
            ax.tick_params(colors="#D87093")
            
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

if __name__ == "__main__":
    nombre_del_archivo = "Muestra/muestra4s.csv"
    analizador = EDAAnalisis(nombre_del_archivo)

    if analizador.df is not None:
        print("--- Análisis Exploratorio ---")
        analizador.mostrar_tabla_inicial()
        
        for columna in analizador.numeric_cols:
            if columna.lower() != 'id':
                print(f"\nAnalizando Sensor: {columna.upper()}")
                analizador.resumen_cinco_numeros(columna)
                analizador.box_plot(columna)
                analizador.grafico_tallo_y_hojas(columna)
                analizador.detectar_outliers(columna)

        analizador.matriz_dispersion()
        analizador.mapa_calor()
        
        print("\n--- Análisis Exitoso ---")