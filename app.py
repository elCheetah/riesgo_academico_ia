import json
import pandas as pd
import streamlit as st

from modulos.configuracion import (
    RUTA_MODELO,
    RUTA_DATOS_PROCESADOS,
    RUTA_METRICAS,
    RUTA_IMPORTANCIAS,
    MATERIAS_PREDETERMINADAS
)
from modulos.procesamiento import calcular_notas_individuales
from modulos.prediccion import predecir_riesgo_individual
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


st.set_page_config(
    page_title="Riesgo Académico IA",
    page_icon="🎓",
    layout="wide"
)


def cargar_datos_procesados():
    if not RUTA_DATOS_PROCESADOS.exists():
        return None

    return pd.read_csv(RUTA_DATOS_PROCESADOS)


def cargar_metricas():
    if not RUTA_METRICAS.exists():
        return None

    with open(RUTA_METRICAS, "r", encoding="utf-8") as archivo:
        return json.load(archivo)


def cargar_importancias():
    if not RUTA_IMPORTANCIAS.exists():
        return None

    return pd.read_csv(RUTA_IMPORTANCIAS)


def mostrar_inicio():
    st.title("Sistema de identificación de estudiantes con riesgo de reprobar")
    st.write(
        "Proyecto de Inteligencia Artificial basado en Aprendizaje Supervisado, "
        "Clasificación y Optimización usando Random Forest."
    )

    st.info(
        "Primero genera o coloca un dataset en la carpeta datos. "
        "Luego ejecuta: python scripts/entrenar_modelo.py"
    )

    st.markdown(
        """
        **El sistema permite:**

        - Entrenar con archivo CSV o XLSX.
        - Usar 1000 datos o más.
        - Entrenar con varias materias.
        - Calcular notas con pesos 60%, 30% y 10%.
        - Optimizar Random Forest con GridSearchCV.
        - Mostrar gráficas del comportamiento del dataset.
        - Consultar a un estudiante en una materia específica.
        """
    )


def mostrar_dataset():
    st.header("Dataset procesado")

    datos = cargar_datos_procesados()

    if datos is None:
        st.warning("Todavía no existe reportes/datos_procesados.csv. Entrena primero el modelo.")
        return

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Registros", len(datos))

    with col2:
        st.metric("Materias", datos["materia"].nunique())

    with col3:
        st.metric("Promedio general", f"{datos['promedio_final'].mean():.2f}")

    with col4:
        st.metric("Riesgo promedio", f"{datos['riesgo_reprobacion'].mean() * 100:.1f}%")

    st.subheader("Primeros registros")
    st.dataframe(datos.head(30))


def mostrar_graficas():
    st.header("Gráficas del comportamiento académico")

    datos = cargar_datos_procesados()
    metricas = cargar_metricas()
    importancias = cargar_importancias()

    if datos is None:
        st.warning("No hay datos procesados. Entrena primero el modelo.")
        return

    col1, col2 = st.columns(2)

    with col1:
        st.pyplot(grafica_distribucion_general(datos))

    with col2:
        st.pyplot(grafica_aprobados_reprobados_materia(datos))

    col3, col4 = st.columns(2)

    with col3:
        st.pyplot(grafica_promedio_por_materia(datos))

    with col4:
        st.pyplot(grafica_relacion_examenes(datos))

    col5, col6 = st.columns(2)

    with col5:
        st.pyplot(grafica_riesgo_por_materia(datos))

    with col6:
        st.pyplot(grafica_comparacion_componentes(datos))

    if importancias is not None:
        st.pyplot(grafica_importancia_variables(importancias))

    if metricas is not None:
        st.pyplot(grafica_matriz_confusion(metricas))


def mostrar_entrenamiento():
    st.header("Entrenamiento y evaluación del modelo")

    metricas = cargar_metricas()
    importancias = cargar_importancias()

    if metricas is None:
        st.warning("Todavía no hay métricas. Ejecuta: python scripts/entrenar_modelo.py")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Datos totales", metricas["cantidad_total_datos"])

    with col2:
        st.metric("Datos entrenamiento", metricas["datos_entrenamiento"])

    with col3:
        st.metric("Datos prueba", metricas["datos_prueba"])

    st.subheader("Métricas")

    col4, col5, col6, col7, col8 = st.columns(5)

    with col4:
        st.metric("Exactitud", metricas["exactitud"])

    with col5:
        st.metric("Precisión", metricas["precision"])

    with col6:
        st.metric("Recall", metricas["sensibilidad_recall"])

    with col7:
        st.metric("F1-Score", metricas["f1_score"])

    with col8:
        st.metric("AUC-ROC", metricas["auc_roc"])

    st.subheader("Mejores hiperparámetros")
    st.json(metricas["mejores_parametros"])

    col_a, col_b = st.columns(2)

    with col_a:
        st.pyplot(grafica_matriz_confusion(metricas))

    with col_b:
        if importancias is not None:
            st.pyplot(grafica_importancia_variables(importancias))

    st.subheader("Reporte de clasificación")
    st.text(metricas["reporte_clasificacion"])


def mostrar_consulta_individual():
    st.header("Consulta individual")

    if not RUTA_MODELO.exists():
        st.error("No existe modelo entrenado. Ejecuta primero: python scripts/entrenar_modelo.py")
        return

    datos = cargar_datos_procesados()

    if datos is not None:
        materias = sorted(datos["materia"].unique().tolist())
    else:
        materias = MATERIAS_PREDETERMINADAS

    materia = st.selectbox("Materia", materias)

    st.subheader("Primer parcial")

    col1, col2, col3 = st.columns(3)

    with col1:
        examen_1 = st.number_input("Examen 1", 0, 100, 50)

    with col2:
        practica_1 = st.number_input("Práctica grupal 1", 0, 100, 70)

    with col3:
        tareas_1 = st.number_input("Tareas individuales 1", 0, 100, 60)

    st.subheader("Segundo parcial")

    col4, col5, col6 = st.columns(3)

    with col4:
        examen_2 = st.number_input("Examen 2", 0, 100, 50)

    with col5:
        practica_2 = st.number_input("Práctica grupal 2", 0, 100, 70)

    with col6:
        tareas_2 = st.number_input("Tareas individuales 2", 0, 100, 60)

    primer_parcial, segundo_parcial, promedio_final = calcular_notas_individuales(
        examen_1,
        practica_1,
        tareas_1,
        examen_2,
        practica_2,
        tareas_2
    )

    st.subheader("Cálculo académico")

    col7, col8, col9 = st.columns(3)

    with col7:
        st.metric("Primer parcial", f"{primer_parcial:.2f}")

    with col8:
        st.metric("Segundo parcial", f"{segundo_parcial:.2f}")

    with col9:
        st.metric("Promedio final", f"{promedio_final:.2f}")

    if st.button("Predecir riesgo"):
        resultado = predecir_riesgo_individual(
            materia,
            examen_1,
            practica_1,
            tareas_1,
            examen_2,
            practica_2,
            tareas_2
        )

        st.subheader("Resultado del modelo")

        col10, col11 = st.columns(2)

        with col10:
            st.metric("Probabilidad de aprobar", f"{resultado['probabilidad_aprobar']:.1%}")

        with col11:
            st.metric("Probabilidad de reprobar", f"{resultado['probabilidad_reprobar']:.1%}")

        if resultado["prediccion"] == 1:
            st.error("Resultado: estudiante con riesgo de reprobar")
            st.write("Recomendación: realizar seguimiento, tutorías y refuerzo académico.")
        else:
            st.success("Resultado: estudiante sin riesgo de reprobar")
            st.write("Recomendación: mantener el seguimiento académico regular.")


def main():
    menu = st.sidebar.radio(
        "Menú principal",
        [
            "Inicio",
            "Dataset",
            "Gráficas",
            "Entrenamiento",
            "Consulta individual"
        ]
    )

    if menu == "Inicio":
        mostrar_inicio()
    elif menu == "Dataset":
        mostrar_dataset()
    elif menu == "Gráficas":
        mostrar_graficas()
    elif menu == "Entrenamiento":
        mostrar_entrenamiento()
    elif menu == "Consulta individual":
        mostrar_consulta_individual()


if __name__ == "__main__":
    main()
