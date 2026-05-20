def procesar_datos(datos):
    datos = datos.copy()

    datos["aprobo_num"] = datos["aprobo"].map({
        "Si": 1,
        "No": 0
    })

    return datos
