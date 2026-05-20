import joblib

from modulos.configuracion import RUTA_MODELO, RUTA_COLUMNAS
from modulos.procesamiento import preparar_dato_individual


def cargar_modelo_entrenado():
    """Carga el modelo entrenado."""
    if not RUTA_MODELO.exists():
        raise FileNotFoundError("No existe el modelo. Ejecuta primero scripts/entrenar_modelo.py")

    return joblib.load(RUTA_MODELO)


def cargar_columnas_modelo():
    """Carga las columnas usadas en el entrenamiento."""
    if not RUTA_COLUMNAS.exists():
        raise FileNotFoundError("No existe columnas_modelo.pkl")

    return joblib.load(RUTA_COLUMNAS)


def predecir_riesgo_individual(
    materia,
    examen_1,
    practica_1,
    tareas_1,
    examen_2,
    practica_2,
    tareas_2
):
    """Predice riesgo para un estudiante en una materia."""
    modelo = cargar_modelo_entrenado()
    columnas = cargar_columnas_modelo()

    dato = preparar_dato_individual(
        materia,
        examen_1,
        practica_1,
        tareas_1,
        examen_2,
        practica_2,
        tareas_2
    )

    dato = dato[columnas]

    prediccion = modelo.predict(dato)[0]
    probabilidad_reprobar = modelo.predict_proba(dato)[0][1]
    probabilidad_aprobar = 1 - probabilidad_reprobar

    return {
        "prediccion": int(prediccion),
        "probabilidad_reprobar": float(probabilidad_reprobar),
        "probabilidad_aprobar": float(probabilidad_aprobar),
        "resultado": "Con riesgo de reprobar" if prediccion == 1 else "Sin riesgo de reprobar"
    }
