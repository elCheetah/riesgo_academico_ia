import sys
import os
import json
from pathlib import Path

RUTA_PROYECTO = Path(__file__).resolve().parents[1]
sys.path.append(str(RUTA_PROYECTO))

from modulos.carga_datos import cargar_datos
from modulos.procesamiento import procesar_datos
from modulos.evaluacion import evaluar_modelos
from modulos.modelo import entrenar_modelos, guardar_modelos
from modulos.graficas import guardar_graficas
from modulos.configuracion import (
    RUTA_REPORTE_DATOS_PROCESADOS,
    RUTA_REPORTE_METRICAS,
    RUTA_REPORTE_PREDICCIONES,
    RUTA_REPORTE_IMPORTANCIA,
)


def guardar_reportes(datos, modelos, metricas):
    os.makedirs("reportes", exist_ok=True)

    datos.to_csv(RUTA_REPORTE_DATOS_PROCESADOS, index=False, encoding="utf-8")

    with open(RUTA_REPORTE_METRICAS, "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=4, ensure_ascii=False)

    muestra = datos.head(10).copy()
    X = muestra[modelos["features_caso_2"]]

    muestra["riesgo_predicho"] = modelos["modelo_riesgo_caso2"].predict(X)
    muestra["nota_segundo_estimada"] = modelos["modelo_nota_segundo"].predict(X)
    muestra.to_csv(RUTA_REPORTE_PREDICCIONES, index=False, encoding="utf-8")

    importancias = modelos["modelo_riesgo_caso2"].feature_importances_
    with open(RUTA_REPORTE_IMPORTANCIA, "w", encoding="utf-8") as archivo:
        archivo.write("variable,importancia\n")
        for variable, importancia in zip(modelos["features_caso_2"], importancias):
            archivo.write(f"{variable},{importancia}\n")


def main():
    print("Cargando datos...")
    datos = cargar_datos()

    print("Procesando datos...")
    datos = procesar_datos(datos)

    print("Evaluando modelos...")
    metricas, matriz_confusion = evaluar_modelos(datos)

    print("Entrenando modelos finales...")
    modelos = entrenar_modelos(datos)
    modelos["metricas"] = metricas

    print("Guardando modelos...")
    guardar_modelos(modelos)

    print("Generando reportes...")
    guardar_reportes(datos, modelos, metricas)

    print("Generando gráficas...")
    guardar_graficas(datos, metricas, matriz_confusion)

    print()
    print("Proceso terminado correctamente.")
    print("Archivos generados:")
    print("- modelos/modelo_riesgo.pkl")
    print("- modelos/columnas_modelo.pkl")
    print("- reportes/datos_procesados.csv")
    print("- reportes/metricas_modelo.json")
    print("- reportes/predicciones_prueba.csv")
    print("- reportes/importancia_variables.csv")
    print("- graficas/*.png")


if __name__ == "__main__":
    main()
