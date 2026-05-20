import matplotlib.pyplot as plt
import pandas as pd


def grafica_distribucion_general(datos):
    """Gráfica 1: aprobados y reprobados."""
    conteo = datos["estado"].value_counts()

    fig, ax = plt.subplots()
    conteo.plot(kind="bar", ax=ax)
    ax.set_title("Distribución general de aprobados y reprobados")
    ax.set_xlabel("Estado")
    ax.set_ylabel("Cantidad")
    ax.tick_params(axis="x", rotation=20)

    return fig


def grafica_aprobados_reprobados_materia(datos):
    """Gráfica 2: estados por materia."""
    tabla = pd.crosstab(datos["materia"], datos["estado"])

    fig, ax = plt.subplots()
    tabla.plot(kind="bar", ax=ax)
    ax.set_title("Aprobados y reprobados por materia")
    ax.set_xlabel("Materia")
    ax.set_ylabel("Cantidad")
    ax.tick_params(axis="x", rotation=30)

    return fig


def grafica_promedio_por_materia(datos):
    """Gráfica 3: promedio final por materia."""
    promedio = datos.groupby("materia")["promedio_final"].mean().sort_values()

    fig, ax = plt.subplots()
    promedio.plot(kind="bar", ax=ax)
    ax.set_title("Promedio final por materia")
    ax.set_xlabel("Materia")
    ax.set_ylabel("Promedio final")
    ax.tick_params(axis="x", rotation=30)

    return fig


def grafica_relacion_examenes(datos):
    """Gráfica 4: relación examen 1 y examen 2."""
    fig, ax = plt.subplots()
    ax.scatter(datos["examen_1"], datos["examen_2"], alpha=0.6)
    ax.set_title("Relación entre examen 1 y examen 2")
    ax.set_xlabel("Examen 1")
    ax.set_ylabel("Examen 2")

    return fig


def grafica_riesgo_por_materia(datos):
    """Gráfica 5: porcentaje de riesgo por materia."""
    riesgo = datos.groupby("materia")["riesgo_reprobacion"].mean() * 100
    riesgo = riesgo.sort_values(ascending=False)

    fig, ax = plt.subplots()
    riesgo.plot(kind="bar", ax=ax)
    ax.set_title("Porcentaje de riesgo por materia")
    ax.set_xlabel("Materia")
    ax.set_ylabel("Riesgo de reprobación (%)")
    ax.tick_params(axis="x", rotation=30)

    return fig


def grafica_importancia_variables(importancias):
    """Gráfica 6: importancia de variables."""
    principales = importancias.head(12).sort_values(by="importancia")

    fig, ax = plt.subplots()
    ax.barh(principales["variable"], principales["importancia"])
    ax.set_title("Importancia de variables del modelo")
    ax.set_xlabel("Importancia")
    ax.set_ylabel("Variable")

    return fig


def grafica_matriz_confusion(metricas):
    """Gráfica 7: matriz de confusión."""
    matriz = metricas["matriz_confusion"]

    fig, ax = plt.subplots()
    imagen = ax.imshow(matriz)

    ax.set_title("Matriz de confusión")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Sin riesgo", "En riesgo"])
    ax.set_yticklabels(["Sin riesgo", "En riesgo"])

    for i in range(len(matriz)):
        for j in range(len(matriz[i])):
            ax.text(j, i, matriz[i][j], ha="center", va="center")

    fig.colorbar(imagen)

    return fig


def grafica_comparacion_componentes(datos):
    """Gráfica 8: promedio de componentes por materia."""
    resumen = datos.groupby("materia")[
        ["examen_1", "practica_1", "tareas_1", "examen_2", "practica_2", "tareas_2"]
    ].mean()

    fig, ax = plt.subplots()
    resumen.plot(kind="bar", ax=ax)
    ax.set_title("Promedio de componentes por materia")
    ax.set_xlabel("Materia")
    ax.set_ylabel("Promedio")
    ax.tick_params(axis="x", rotation=30)

    return fig
