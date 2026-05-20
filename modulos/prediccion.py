import pandas as pd


def obtener_probabilidad_aprobar(modelo_aprobo, datos):
    clases = list(modelo_aprobo.classes_)
    probabilidades = modelo_aprobo.predict_proba(datos)[0]

    if 1 in clases:
        return probabilidades[clases.index(1)] * 100

    return 0


def predecir_caso_1(modelos, datos_usuario):
    X = pd.DataFrame([datos_usuario], columns=modelos["features_caso_1"])

    riesgo = modelos["modelo_riesgo_caso1"].predict(X)[0]
    probabilidad = obtener_probabilidad_aprobar(
        modelos["modelo_aprobo_caso1"],
        X
    )

    return riesgo, probabilidad


def predecir_caso_2(modelos, datos_usuario):
    X = pd.DataFrame([datos_usuario], columns=modelos["features_caso_2"])

    riesgo = modelos["modelo_riesgo_caso2"].predict(X)[0]
    probabilidad = obtener_probabilidad_aprobar(
        modelos["modelo_aprobo_caso2"],
        X
    )
    nota_estimada = modelos["modelo_nota_segundo"].predict(X)[0]

    return riesgo, probabilidad, nota_estimada


def generar_recomendaciones(datos_usuario, riesgo, probabilidad):
    recomendaciones = []

    horas = float(datos_usuario.get(
        "horas_estudio_segundo_parcial",
        datos_usuario.get("horas_estudio_primer_parcial", 0)
    ))

    tareas = float(datos_usuario.get(
        "tareas_segundo_parcial",
        datos_usuario.get("tareas_primer_parcial", 0)
    ))

    actividades = float(datos_usuario.get(
        "actividades_segundo_parcial",
        datos_usuario.get("actividades_primer_parcial", 0)
    ))

    faltas = int(datos_usuario.get(
        "faltas_segundo_parcial",
        datos_usuario.get("faltas_primer_parcial", 0)
    ))

    if riesgo == "Alto":
        horas_meta = 8
        tareas_meta = 85
        actividades_meta = 85
    elif riesgo == "Medio":
        horas_meta = 6
        tareas_meta = 80
        actividades_meta = 80
    else:
        horas_meta = 5
        tareas_meta = 75
        actividades_meta = 75

    if horas < horas_meta:
        recomendaciones.append(
            f"Sube tus horas de estudio de {horas:g} a por lo menos {horas_meta} horas por semana."
        )
    else:
        recomendaciones.append(
            f"Mantén tus horas de estudio en {horas:g} horas por semana o más."
        )

    if tareas < tareas_meta:
        recomendaciones.append(
            f"Aumenta tus tareas entregadas de {tareas:g}% a mínimo {tareas_meta}%."
        )
    else:
        recomendaciones.append(
            f"Mantén tus tareas entregadas en {tareas:g}% o más."
        )

    if actividades < actividades_meta:
        recomendaciones.append(
            f"Sube tus actividades realizadas de {actividades:g}% a mínimo {actividades_meta}%."
        )
    else:
        recomendaciones.append(
            f"Mantén tus actividades realizadas en {actividades:g}% o más."
        )

    if faltas > 3:
        recomendaciones.append(
            f"Tienes {faltas} faltas. Trata de no aumentar más y procura mantenerte como máximo en 2 o 3 faltas."
        )
    else:
        recomendaciones.append(
            f"Tus faltas están controladas ({faltas}). Evita acumular más faltas."
        )

    if probabilidad < 50:
        recomendaciones.append(
            "Tu probabilidad de aprobar es baja. Necesitas mejorar antes del examen."
        )
    elif probabilidad < 70:
        recomendaciones.append(
            "Todavía puedes aprobar, pero debes mejorar algunos aspectos para reducir el riesgo."
        )
    else:
        recomendaciones.append(
            "Vas por buen camino. Mantén tu ritmo para conservar una buena probabilidad de aprobar."
        )

    return recomendaciones
