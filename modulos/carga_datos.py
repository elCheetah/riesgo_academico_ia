import pandas as pd
from pathlib import Path

from modulos.configuracion import COLUMNAS_BASE


def leer_dataset(ruta_archivo):
    """Lee un dataset CSV o XLSX."""
    ruta = Path(ruta_archivo)

    if not ruta.exists():
        raise FileNotFoundError(f"No existe el archivo: {ruta}")

    if ruta.suffix.lower() == ".xlsx":
        datos = pd.read_excel(ruta)
    elif ruta.suffix.lower() == ".csv":
        datos = pd.read_csv(ruta)
    else:
        raise ValueError("Formato no válido. Usa un archivo .xlsx o .csv")

    return datos


def buscar_dataset_en_carpeta(carpeta_datos):
    """Busca automáticamente un archivo de datos."""
    carpeta = Path(carpeta_datos)

    archivos_xlsx = list(carpeta.glob("*.xlsx"))
    archivos_csv = list(carpeta.glob("*.csv"))

    archivos = archivos_xlsx + archivos_csv

    if not archivos:
        raise FileNotFoundError(
            "No se encontró dataset en la carpeta datos. "
            "Coloca un archivo .xlsx o .csv."
        )

    return archivos[0]


def validar_columnas(datos):
    """Verifica columnas obligatorias."""
    faltantes = [columna for columna in COLUMNAS_BASE if columna not in datos.columns]

    if faltantes:
        raise ValueError("Faltan columnas: " + ", ".join(faltantes))


def limpiar_dataset(datos):
    """Limpia columnas y valores de notas."""
    datos = datos.copy()
    validar_columnas(datos)

    datos = datos[COLUMNAS_BASE]
    datos["estudiante"] = datos["estudiante"].astype(str)
    datos["materia"] = datos["materia"].astype(str).str.strip()

    columnas_notas = [
        "examen_1",
        "practica_1",
        "tareas_1",
        "examen_2",
        "practica_2",
        "tareas_2"
    ]

    for columna in columnas_notas:
        datos[columna] = pd.to_numeric(datos[columna], errors="coerce")
        datos[columna] = datos[columna].fillna(datos[columna].median())
        datos[columna] = datos[columna].clip(0, 100)

    return datos
