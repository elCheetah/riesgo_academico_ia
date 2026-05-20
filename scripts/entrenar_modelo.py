import json
import joblib
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

RUTA_BASE = Path(__file__).resolve().parent.parent
sys.path.append(str(RUTA_BASE))

from modulos.configuracion import (
    CARPETA_DATOS,
    CARPETA_MODELOS,
    CARPETA_REPORTES,
    CARPETA_GRAFICAS,
    RUTA_MODELO,
    RUTA_COLUMNAS,
    RUTA_DATOS_PROCESADOS,
    COLUMNAS_ENTRADA,
    COLUMNA_OBJETIVO
)
from modulos.carga_datos import buscar_dataset_en_carpeta, leer_dataset, limpiar_dataset
from modulos.procesamiento import agregar_notas_calculadas
from modulos.modelo import crear_pipeline_modelo, crear_busqueda_optimizada
from modulos.evaluacion import (
    evaluar_modelo,
    guardar_metricas,
    guardar_importancia_variables
)
from modulos.graficas import (
    grafica_distribucion_general,
    grafica_aprobados_reprobados_materia,
    grafica_promedio_por_materia,
    grafica_relacion_examenes,
    grafica_riesgo_por_materia,
    grafica_importancia_variables,
    grafica_matriz_confusion,
    grafica_comparacion_componentes
)


def crear_carpetas():
    """Crea carpetas necesarias."""
    CARPETA_DATOS.mkdir(exist_ok=True)
    CARPETA_MODELOS.mkdir(exist_ok=True)
    CARPETA_REPORTES.mkdir(exist_ok=True)
    CARPETA_GRAFICAS.mkdir(exist_ok=True)


def guardar_graficas(datos, metricas, importancias):
    """Guarda gráficas como imágenes."""
    graficas = {
        "01_distribucion_general.png": grafica_distribucion_general(datos),
        "02_aprobados_reprobados_materia.png": grafica_aprobados_reprobados_materia(datos),
        "03_promedio_por_materia.png": grafica_promedio_por_materia(datos),
        "04_relacion_examenes.png": grafica_relacion_examenes(datos),
        "05_riesgo_por_materia.png": grafica_riesgo_por_materia(datos),
        "06_importancia_variables.png": grafica_importancia_variables(importancias),
        "07_matriz_confusion.png": grafica_matriz_confusion(metricas),
        "08_componentes_por_materia.png": grafica_comparacion_componentes(datos)
    }

    for nombre, figura in graficas.items():
        figura.savefig(CARPETA_GRAFICAS / nombre, bbox_inches="tight")


def main():
    crear_carpetas()

    ruta_dataset = buscar_dataset_en_carpeta(CARPETA_DATOS)

    print(f"Dataset encontrado: {ruta_dataset}")

    datos = leer_dataset(ruta_dataset)
    datos = limpiar_dataset(datos)
    datos = agregar_notas_calculadas(datos)

    datos.to_csv(RUTA_DATOS_PROCESADOS, index=False, encoding="utf-8-sig")

    x = datos[COLUMNAS_ENTRADA]
    y = datos[COLUMNA_OBJETIVO]

    x_entrenamiento, x_prueba, y_entrenamiento, y_prueba = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    pipeline = crear_pipeline_modelo()
    busqueda = crear_busqueda_optimizada(pipeline)

    print("Entrenando modelo Random Forest con GridSearchCV...")
    busqueda.fit(x_entrenamiento, y_entrenamiento)

    mejor_modelo = busqueda.best_estimator_

    metricas = evaluar_modelo(mejor_modelo, x_prueba, y_prueba)
    metricas["cantidad_total_datos"] = int(len(datos))
    metricas["datos_entrenamiento"] = int(len(x_entrenamiento))
    metricas["datos_prueba"] = int(len(x_prueba))
    metricas["mejores_parametros"] = busqueda.best_params_

    guardar_metricas(metricas)

    importancias = guardar_importancia_variables(mejor_modelo)

    joblib.dump(mejor_modelo, RUTA_MODELO)
    joblib.dump(COLUMNAS_ENTRADA, RUTA_COLUMNAS)

    guardar_graficas(datos, metricas, importancias)

    print("\nModelo entrenado correctamente.")
    print(f"Datos usados: {len(datos)}")
    print(f"Exactitud: {metricas['exactitud']}")
    print(f"Precisión: {metricas['precision']}")
    print(f"Recall: {metricas['sensibilidad_recall']}")
    print(f"F1-Score: {metricas['f1_score']}")
    print(f"AUC-ROC: {metricas['auc_roc']}")
    print("\nMejores parámetros:")
    print(json.dumps(busqueda.best_params_, indent=4, ensure_ascii=False))
    print(f"\nModelo guardado en: {RUTA_MODELO}")


if __name__ == "__main__":
    main()
