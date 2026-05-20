import os
import pickle
import joblib

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from modulos.configuracion import (
    RUTA_MODELO,
    RUTA_COLUMNAS,
    FEATURES_CASO_1,
    FEATURES_CASO_2,
    COLUMNA_RIESGO,
    COLUMNA_NOTA_SEGUNDO,
)


def crear_clasificador(n_estimators=200):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )


def crear_regresor(n_estimators=200):
    return RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42
    )


def entrenar_modelos(datos):
    X1 = datos[FEATURES_CASO_1]
    X2 = datos[FEATURES_CASO_2]

    y_riesgo = datos[COLUMNA_RIESGO]
    y_aprobo = datos["aprobo_num"]
    y_nota_segundo = datos[COLUMNA_NOTA_SEGUNDO]

    modelo_riesgo_caso1 = crear_clasificador(150)
    modelo_aprobo_caso1 = crear_clasificador(150)

    modelo_riesgo_caso2 = crear_clasificador(200)
    modelo_aprobo_caso2 = crear_clasificador(200)
    modelo_nota_segundo = crear_regresor(200)

    modelo_riesgo_caso1.fit(X1, y_riesgo)
    modelo_aprobo_caso1.fit(X1, y_aprobo)

    modelo_riesgo_caso2.fit(X2, y_riesgo)
    modelo_aprobo_caso2.fit(X2, y_aprobo)
    modelo_nota_segundo.fit(X2, y_nota_segundo)

    modelos = {
        "features_caso_1": FEATURES_CASO_1,
        "features_caso_2": FEATURES_CASO_2,
        "modelo_riesgo_caso1": modelo_riesgo_caso1,
        "modelo_aprobo_caso1": modelo_aprobo_caso1,
        "modelo_riesgo_caso2": modelo_riesgo_caso2,
        "modelo_aprobo_caso2": modelo_aprobo_caso2,
        "modelo_nota_segundo": modelo_nota_segundo,
    }

    return modelos


def guardar_modelos(modelos):
    os.makedirs("modelos", exist_ok=True)

    joblib.dump(modelos, RUTA_MODELO)

    columnas = {
        "features_caso_1": FEATURES_CASO_1,
        "features_caso_2": FEATURES_CASO_2,
    }

    with open(RUTA_COLUMNAS, "wb") as archivo:
        pickle.dump(columnas, archivo)


def cargar_modelos():
    if not os.path.exists(RUTA_MODELO):
        return None

    return joblib.load(RUTA_MODELO)
