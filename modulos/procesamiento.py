import pandas as pd


def calcular_primer_parcial(datos):
    """Calcula primer parcial con pesos reales."""
    return (
        datos["examen_1"] * 0.60 +
        datos["practica_1"] * 0.30 +
        datos["tareas_1"] * 0.10
    )


def calcular_segundo_parcial(datos):
    """Calcula segundo parcial con pesos reales."""
    return (
        datos["examen_2"] * 0.60 +
        datos["practica_2"] * 0.30 +
        datos["tareas_2"] * 0.10
    )


def agregar_notas_calculadas(datos):
    """Agrega parciales, promedio y estado."""
    datos = datos.copy()

    datos["primer_parcial"] = calcular_primer_parcial(datos)
    datos["segundo_parcial"] = calcular_segundo_parcial(datos)
    datos["promedio_final"] = (
        datos["primer_parcial"] + datos["segundo_parcial"]
    ) / 2

    datos["riesgo_reprobacion"] = datos["promedio_final"].apply(
        lambda promedio: 1 if promedio < 51 else 0
    )

    datos["estado"] = datos["riesgo_reprobacion"].apply(
        lambda valor: "Reprobado / En riesgo" if valor == 1 else "Aprobado / Sin riesgo"
    )

    return datos


def preparar_dato_individual(
    materia,
    examen_1,
    practica_1,
    tareas_1,
    examen_2,
    practica_2,
    tareas_2
):
    """Prepara un registro individual para predecir."""
    return pd.DataFrame([{
        "materia": materia,
        "examen_1": examen_1,
        "practica_1": practica_1,
        "tareas_1": tareas_1,
        "examen_2": examen_2,
        "practica_2": practica_2,
        "tareas_2": tareas_2
    }])


def calcular_notas_individuales(
    examen_1,
    practica_1,
    tareas_1,
    examen_2,
    practica_2,
    tareas_2
):
    """Calcula notas de una consulta individual."""
    primer_parcial = examen_1 * 0.60 + practica_1 * 0.30 + tareas_1 * 0.10
    segundo_parcial = examen_2 * 0.60 + practica_2 * 0.30 + tareas_2 * 0.10
    promedio_final = (primer_parcial + segundo_parcial) / 2

    return primer_parcial, segundo_parcial, promedio_final
