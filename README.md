# Riesgo Académico IA

Proyecto de Inteligencia Artificial para identificar estudiantes con riesgo de reprobar por materia usando Random Forest.

## Comandos principales

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/entrenar_modelo.py
streamlit run app.py
```

## Columnas requeridas

- estudiante
- materia
- examen_1
- practica_1
- tareas_1
- examen_2
- practica_2
- tareas_2

El dataset puede ser CSV o XLSX.
