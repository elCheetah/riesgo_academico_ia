import streamlit as st

from modulos.modelo import cargar_modelos
from modulos.prediccion import (
    predecir_caso_1,
    predecir_caso_2,
    generar_recomendaciones,
)

st.set_page_config(
    page_title="Predicción de Riesgo Académico",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Predicción de Riesgo Académico")
st.write(
    "Este sistema predice si el estudiante puede aprobar o está en riesgo académico, "
    "usando datos del primer parcial y datos actuales del segundo parcial."
)

modelos = cargar_modelos()

if modelos is None:
    st.error("No se encontró el modelo entrenado.")
    st.info("Primero ejecuta este comando desde la raíz del proyecto:")
    st.code("python scripts/entrenar_modelo.py")
    st.stop()

opcion = st.sidebar.radio(
    "Selecciona el tipo de predicción",
    [
        "Caso 1: Datos del primer parcial",
        "Caso 2: Primer parcial + segundo parcial sin nota"
    ]
)

st.sidebar.info(
    "En el Caso 2 no se ingresa la nota del segundo parcial, porque el sistema la estima antes del examen."
)


def mostrar_resultado(riesgo, probabilidad, recomendaciones, nota_estimada=None):
    st.subheader("Resultado de la predicción")

    if riesgo == "Bajo":
        st.success(f"Riesgo académico: {riesgo}")
    elif riesgo == "Medio":
        st.warning(f"Riesgo académico: {riesgo}")
    else:
        st.error(f"Riesgo académico: {riesgo}")

    st.metric("Probabilidad estimada de aprobar", f"{probabilidad:.1f}%")

    if nota_estimada is not None:
        st.metric("Nota estimada del segundo parcial", f"{nota_estimada:.1f}/100")

    st.subheader("Recomendaciones personalizadas")
    for recomendacion in recomendaciones:
        st.write("✅ " + recomendacion)


if opcion == "Caso 1: Datos del primer parcial":
    st.header("Caso 1: Predicción con datos del primer parcial")

    with st.form("form_caso_1"):
        nota_primer_parcial = st.number_input("Nota del primer parcial", 0.0, 100.0, 50.0)
        tareas_primer_parcial = st.number_input("Tareas del primer parcial (%)", 0.0, 100.0, 60.0)
        actividades_primer_parcial = st.number_input("Actividades del primer parcial (%)", 0.0, 100.0, 60.0)
        faltas_primer_parcial = st.number_input("Faltas del primer parcial", 0, 30, 3)
        horas_estudio_primer_parcial = st.number_input("Horas de estudio por semana en el primer parcial", 0.0, 40.0, 4.0)

        enviar = st.form_submit_button("Predecir")

    if enviar:
        datos_usuario = {
            "nota_primer_parcial": nota_primer_parcial,
            "tareas_primer_parcial": tareas_primer_parcial,
            "actividades_primer_parcial": actividades_primer_parcial,
            "faltas_primer_parcial": faltas_primer_parcial,
            "horas_estudio_primer_parcial": horas_estudio_primer_parcial,
        }

        riesgo, probabilidad = predecir_caso_1(modelos, datos_usuario)
        recomendaciones = generar_recomendaciones(datos_usuario, riesgo, probabilidad)
        mostrar_resultado(riesgo, probabilidad, recomendaciones)

else:
    st.header("Caso 2: Predicción antes del segundo parcial")
    st.write(
        "Aquí no se ingresa la nota del segundo parcial. "
        "El sistema la estima usando datos actuales de tareas, actividades, faltas y horas de estudio."
    )

    with st.form("form_caso_2"):
        st.subheader("Datos del primer parcial")
        nota_primer_parcial = st.number_input("Nota del primer parcial", 0.0, 100.0, 50.0)
        tareas_primer_parcial = st.number_input("Tareas del primer parcial (%)", 0.0, 100.0, 60.0)
        actividades_primer_parcial = st.number_input("Actividades del primer parcial (%)", 0.0, 100.0, 60.0)
        faltas_primer_parcial = st.number_input("Faltas del primer parcial", 0, 30, 3)
        horas_estudio_primer_parcial = st.number_input("Horas de estudio por semana en el primer parcial", 0.0, 40.0, 4.0)

        st.subheader("Datos actuales del segundo parcial")
        tareas_segundo_parcial = st.number_input("Tareas del segundo parcial (%)", 0.0, 100.0, 60.0)
        actividades_segundo_parcial = st.number_input("Actividades del segundo parcial (%)", 0.0, 100.0, 60.0)
        faltas_segundo_parcial = st.number_input("Faltas del segundo parcial", 0, 30, 2)
        horas_estudio_segundo_parcial = st.number_input("Horas de estudio por semana para el segundo parcial", 0.0, 40.0, 4.0)

        enviar = st.form_submit_button("Predecir")

    if enviar:
        datos_usuario = {
            "nota_primer_parcial": nota_primer_parcial,
            "tareas_primer_parcial": tareas_primer_parcial,
            "actividades_primer_parcial": actividades_primer_parcial,
            "faltas_primer_parcial": faltas_primer_parcial,
            "horas_estudio_primer_parcial": horas_estudio_primer_parcial,
            "tareas_segundo_parcial": tareas_segundo_parcial,
            "actividades_segundo_parcial": actividades_segundo_parcial,
            "faltas_segundo_parcial": faltas_segundo_parcial,
            "horas_estudio_segundo_parcial": horas_estudio_segundo_parcial,
        }

        riesgo, probabilidad, nota_estimada = predecir_caso_2(modelos, datos_usuario)
        recomendaciones = generar_recomendaciones(datos_usuario, riesgo, probabilidad)
        mostrar_resultado(riesgo, probabilidad, recomendaciones, nota_estimada)

with st.expander("Ver métricas del modelo"):
    st.json(modelos.get("metricas", {}))
