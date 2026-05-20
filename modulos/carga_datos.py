import os
import pandas as pd

from modulos.configuracion import RUTA_DATASET_EXCEL, RUTA_DATASET_CSV


def cargar_datos():
    if os.path.exists(RUTA_DATASET_EXCEL):
        return pd.read_excel(RUTA_DATASET_EXCEL)

    if os.path.exists(RUTA_DATASET_CSV):
        return pd.read_csv(RUTA_DATASET_CSV)

    raise FileNotFoundError("No se encontró el dataset en la carpeta datos.")
