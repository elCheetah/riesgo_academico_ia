import json
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from modulos.configuracion import (
    RUTA_METRICAS,
    RUTA_IMPORTANCIAS,
    RUTA_PREDICCIONES_PRUEBA
)


def evaluar_modelo(modelo, x_prueba, y_prueba):
    """Evalúa el modelo entrenado."""
    predicciones = modelo.predict(x_prueba)
    probabilidades = modelo.predict_proba(x_prueba)[:, 1]

    metricas = {
        "exactitud": round(float(accuracy_score(y_prueba, predicciones)), 4),
        "precision": round(float(precision_score(y_prueba, predicciones, zero_division=0)), 4),
        "sensibilidad_recall": round(float(recall_score(y_prueba, predicciones, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_prueba, predicciones, zero_division=0)), 4),
        "auc_roc": round(float(roc_auc_score(y_prueba, probabilidades)), 4),
        "matriz_confusion": confusion_matrix(y_prueba, predicciones).tolist(),
        "reporte_clasificacion": classification_report(
            y_prueba,
            predicciones,
            zero_division=0
        )
    }

    predicciones_prueba = x_prueba.copy()
    predicciones_prueba["valor_real"] = y_prueba.values
    predicciones_prueba["prediccion"] = predicciones
    predicciones_prueba["probabilidad_reprobar"] = probabilidades
    predicciones_prueba["probabilidad_aprobar"] = 1 - probabilidades
    predicciones_prueba.to_csv(RUTA_PREDICCIONES_PRUEBA, index=False, encoding="utf-8-sig")

    return metricas


def guardar_metricas(metricas):
    """Guarda métricas en JSON."""
    with open(RUTA_METRICAS, "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=4, ensure_ascii=False)


def obtener_importancia_variables(modelo):
    """Extrae importancia de variables del Random Forest."""
    preprocesador = modelo.named_steps["preprocesador"]
    clasificador = modelo.named_steps["clasificador"]

    nombres_materia = preprocesador.named_transformers_["materia"].get_feature_names_out(["materia"])

    nombres_variables = list(nombres_materia) + [
        "examen_1",
        "practica_1",
        "tareas_1",
        "examen_2",
        "practica_2",
        "tareas_2"
    ]

    importancias = clasificador.feature_importances_

    datos_importancia = pd.DataFrame({
        "variable": nombres_variables,
        "importancia": importancias
    }).sort_values(by="importancia", ascending=False)

    return datos_importancia


def guardar_importancia_variables(modelo):
    """Guarda importancia de variables."""
    importancias = obtener_importancia_variables(modelo)
    importancias.to_csv(RUTA_IMPORTANCIAS, index=False, encoding="utf-8-sig")
    return importancias
