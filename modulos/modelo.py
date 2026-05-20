from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def crear_pipeline_modelo():
    """Crea pipeline con codificación de materia y Random Forest."""
    preprocesador = ColumnTransformer(
        transformers=[
            ("materia", OneHotEncoder(handle_unknown="ignore"), ["materia"])
        ],
        remainder="passthrough"
    )

    clasificador = RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )

    pipeline = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("clasificador", clasificador)
        ]
    )

    return pipeline


def crear_busqueda_optimizada(pipeline):
    """Configura GridSearchCV."""
    parametros = {
        "clasificador__n_estimators": [100, 200, 300],
        "clasificador__max_depth": [None, 5, 10, 20],
        "clasificador__min_samples_split": [2, 5, 10],
        "clasificador__min_samples_leaf": [1, 2, 4]
    }

    validacion = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    busqueda = GridSearchCV(
        estimator=pipeline,
        param_grid=parametros,
        scoring="recall",
        cv=validacion,
        n_jobs=-1,
        verbose=1
    )

    return busqueda
