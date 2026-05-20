from sklearn.metrics import accuracy_score, mean_absolute_error, confusion_matrix
from sklearn.model_selection import train_test_split

from modulos.configuracion import (
    FEATURES_CASO_1,
    FEATURES_CASO_2,
    COLUMNA_RIESGO,
    COLUMNA_NOTA_SEGUNDO,
)
from modulos.modelo import crear_clasificador, crear_regresor


def evaluar_modelos(datos):
    metricas = {}

    X1 = datos[FEATURES_CASO_1]
    X2 = datos[FEATURES_CASO_2]

    y_riesgo = datos[COLUMNA_RIESGO]
    y_aprobo = datos["aprobo_num"]
    y_nota_segundo = datos[COLUMNA_NOTA_SEGUNDO]

    X_train, X_test, y_train, y_test = train_test_split(
        X1, y_riesgo, test_size=0.25, random_state=42
    )
    modelo = crear_clasificador(150)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    metricas["accuracy_riesgo_caso1"] = round(accuracy_score(y_test, pred), 3)

    X_train, X_test, y_train, y_test = train_test_split(
        X1, y_aprobo, test_size=0.25, random_state=42
    )
    modelo = crear_clasificador(150)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    metricas["accuracy_aprobo_caso1"] = round(accuracy_score(y_test, pred), 3)

    X_train, X_test, y_train, y_test = train_test_split(
        X2, y_riesgo, test_size=0.25, random_state=42
    )
    modelo = crear_clasificador(200)
    modelo.fit(X_train, y_train)
    pred_riesgo_caso2 = modelo.predict(X_test)
    metricas["accuracy_riesgo_caso2"] = round(accuracy_score(y_test, pred_riesgo_caso2), 3)
    matriz_confusion = confusion_matrix(y_test, pred_riesgo_caso2).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X2, y_aprobo, test_size=0.25, random_state=42
    )
    modelo = crear_clasificador(200)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    metricas["accuracy_aprobo_caso2"] = round(accuracy_score(y_test, pred), 3)

    X_train, X_test, y_train, y_test = train_test_split(
        X2, y_nota_segundo, test_size=0.25, random_state=42
    )
    modelo = crear_regresor(200)
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    metricas["error_promedio_nota_segundo"] = round(mean_absolute_error(y_test, pred), 2)

    return metricas, matriz_confusion
