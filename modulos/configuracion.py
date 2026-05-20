from pathlib import Path

RUTA_BASE = Path(__file__).resolve().parent.parent

CARPETA_DATOS = RUTA_BASE / "datos"
CARPETA_MODELOS = RUTA_BASE / "modelos"
CARPETA_REPORTES = RUTA_BASE / "reportes"
CARPETA_GRAFICAS = RUTA_BASE / "graficas"

RUTA_MODELO = CARPETA_MODELOS / "modelo_riesgo.pkl"
RUTA_COLUMNAS = CARPETA_MODELOS / "columnas_modelo.pkl"
RUTA_DATOS_PROCESADOS = CARPETA_REPORTES / "datos_procesados.csv"
RUTA_METRICAS = CARPETA_REPORTES / "metricas_modelo.json"
RUTA_IMPORTANCIAS = CARPETA_REPORTES / "importancia_variables.csv"
RUTA_PREDICCIONES_PRUEBA = CARPETA_REPORTES / "predicciones_prueba.csv"

COLUMNAS_BASE = [
    "estudiante",
    "materia",
    "examen_1",
    "practica_1",
    "tareas_1",
    "examen_2",
    "practica_2",
    "tareas_2"
]

COLUMNAS_ENTRADA = [
    "materia",
    "examen_1",
    "practica_1",
    "tareas_1",
    "examen_2",
    "practica_2",
    "tareas_2"
]

COLUMNAS_NOTAS = [
    "examen_1",
    "practica_1",
    "tareas_1",
    "examen_2",
    "practica_2",
    "tareas_2"
]

COLUMNA_OBJETIVO = "riesgo_reprobacion"

MATERIAS_PREDETERMINADAS = [
    "Matemáticas",
    "Programación",
    "Física",
    "Estadística",
    "Base de Datos"
]
