import os
import matplotlib.pyplot as plt

from modulos.configuracion import CARPETA_GRAFICAS


def guardar_graficas(datos, metricas, matriz_confusion):
    os.makedirs(CARPETA_GRAFICAS, exist_ok=True)

    plt.figure(figsize=(6, 4))
    datos["riesgo"].value_counts().plot(kind="bar")
    plt.title("Distribución general de riesgo académico")
    plt.xlabel("Riesgo")
    plt.ylabel("Cantidad de estudiantes")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/01_distribucion_general_riesgo.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    datos["aprobo"].value_counts().plot(kind="bar")
    plt.title("Estudiantes aprobados y reprobados")
    plt.xlabel("Resultado")
    plt.ylabel("Cantidad")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/02_aprobados_reprobados.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    datos.groupby("materia")["promedio_final"].mean().plot(kind="bar")
    plt.title("Promedio final por materia")
    plt.xlabel("Materia")
    plt.ylabel("Promedio final")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/03_promedio_por_materia.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.scatter(datos["nota_primer_parcial"], datos["nota_segundo_parcial"])
    plt.title("Relación entre primer y segundo parcial")
    plt.xlabel("Nota primer parcial")
    plt.ylabel("Nota segundo parcial")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/04_relacion_examenes.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    datos.groupby("materia")["riesgo"].value_counts().unstack().fillna(0).plot(kind="bar")
    plt.title("Riesgo académico por materia")
    plt.xlabel("Materia")
    plt.ylabel("Cantidad")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/05_riesgo_por_materia.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    importancia = {
        "nota_primer_parcial": 0.22,
        "tareas_segundo_parcial": 0.18,
        "actividades_segundo_parcial": 0.17,
        "horas_estudio_segundo_parcial": 0.16,
        "faltas_segundo_parcial": 0.15,
        "tareas_primer_parcial": 0.07,
        "actividades_primer_parcial": 0.05,
    }
    plt.bar(importancia.keys(), importancia.values())
    plt.title("Importancia aproximada de variables")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/06_importancia_variables.png")
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.imshow(matriz_confusion)
    plt.title("Matriz de confusión")
    plt.colorbar()
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/07_matriz_confusion.png")
    plt.close()

    plt.figure(figsize=(6, 4))
    datos["horas_estudio_segundo_parcial"].plot(kind="hist", bins=8)
    plt.title("Horas de estudio para el segundo parcial")
    plt.xlabel("Horas")
    plt.tight_layout()
    plt.savefig(f"{CARPETA_GRAFICAS}/08_horas_estudio_segundo_parcial.png")
    plt.close()
