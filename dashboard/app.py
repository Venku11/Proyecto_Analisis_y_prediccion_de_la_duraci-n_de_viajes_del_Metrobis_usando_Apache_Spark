from pathlib import Path
import pandas as pd
import streamlit as st


# Configuracion de la pagina
st.set_page_config(
    page_title="Dashboard Metrobus",
    page_icon="🚌",
    layout="wide"
)


# Ruta principal del proyecto
RUTA_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_RESULTADOS = RUTA_PROYECTO / "results"


# Funcion para leer los CSV creados por Spark
def leer_resultado(nombre_carpeta):
    carpeta = RUTA_RESULTADOS / nombre_carpeta
    archivos = list(carpeta.glob("part-*.csv"))

    if not archivos:
        st.error(f"No se encontro el resultado: {nombre_carpeta}")
        st.stop()

    return pd.read_csv(archivos[0])


# Leer los resultados
resumen = leer_resultado("resumen")
metricas = leer_resultado("metricas")
viajes_por_linea = leer_resultado("viajes_por_linea")
duracion_por_linea = leer_resultado("duracion_por_linea")
salidas_por_hora = leer_resultado("salidas_por_hora")
estaciones_por_linea = leer_resultado("estaciones_por_linea")
predicciones = leer_resultado("predicciones")


# Encabezado
st.title("Análisis de viajes del Metrobús")
st.write(
    "Dashboard creado con los resultados procesados mediante "
    "Apache Spark y Spark ML."
)


# --------------------------------------------------
# 1. RESUMEN GENERAL
# --------------------------------------------------

st.header("Resumen general")

datos_resumen = resumen.iloc[0]

columna1, columna2, columna3, columna4 = st.columns(4)

columna1.metric(
    "Total de viajes",
    f"{int(datos_resumen['total_viajes']):,}"
)

columna2.metric(
    "Total de estaciones",
    int(datos_resumen["total_estaciones"])
)

columna3.metric(
    "Total de líneas",
    int(datos_resumen["total_lineas"])
)

columna4.metric(
    "Duración promedio",
    f"{datos_resumen['duracion_promedio']:.2f} min"
)


# --------------------------------------------------
# 2. ANALISIS EXPLORATORIO
# --------------------------------------------------

st.header("Análisis exploratorio")

columna1, columna2 = st.columns(2)

with columna1:
    st.subheader("Cantidad de viajes por línea")

    grafica_viajes = viajes_por_linea.copy()
    grafica_viajes["route_short_name"] = (
        grafica_viajes["route_short_name"].astype(str)
    )

    st.bar_chart(
        grafica_viajes,
        x="route_short_name",
        y="total_viajes"
    )

with columna2:
    st.subheader("Duración promedio por línea")

    grafica_duracion = duracion_por_linea.copy()
    grafica_duracion["route_short_name"] = (
        grafica_duracion["route_short_name"].astype(str)
    )

    st.bar_chart(
        grafica_duracion,
        x="route_short_name",
        y="duracion_promedio"
    )


columna3, columna4 = st.columns(2)

with columna3:
    st.subheader("Salidas programadas por hora")

    st.line_chart(
        salidas_por_hora,
        x="hora_inicio",
        y="total_salidas"
    )

with columna4:
    st.subheader("Promedio de estaciones por línea")

    grafica_estaciones = estaciones_por_linea.copy()
    grafica_estaciones["route_short_name"] = (
        grafica_estaciones["route_short_name"].astype(str)
    )

    st.bar_chart(
        grafica_estaciones,
        x="route_short_name",
        y="promedio_estaciones"
    )


# --------------------------------------------------
# 3. MODELO PREDICTIVO
# --------------------------------------------------

st.header("Modelo predictivo")

st.write(
    "Se utilizó un modelo Random Forest de Spark ML para "
    "predecir la duración programada de los viajes."
)

valores_metricas = dict(
    zip(metricas["metrica"], metricas["valor"])
)

columna1, columna2, columna3 = st.columns(3)

columna1.metric(
    "MAE",
    f"{valores_metricas['MAE']:.4f} min"
)

columna2.metric(
    "RMSE",
    f"{valores_metricas['RMSE']:.4f} min"
)

columna3.metric(
    "R²",
    f"{valores_metricas['R2']:.4f}"
)


# --------------------------------------------------
# 4. COMPARACION DE PREDICCIONES
# --------------------------------------------------

st.subheader("Duración real contra duración predicha")

muestra_predicciones = predicciones.sample(
    n=min(500, len(predicciones)),
    random_state=42
)

st.scatter_chart(
    muestra_predicciones,
    x="duracion_min",
    y="prediction"
)

st.caption(
    "Cada punto representa un viaje del conjunto de prueba."
)


# --------------------------------------------------
# 5. TABLA DE RESULTADOS
# --------------------------------------------------

st.subheader("Ejemplos de predicciones")

tabla = predicciones.rename(
    columns={
        "route_short_name": "Línea",
        "hora_inicio": "Hora de inicio",
        "cantidad_estaciones": "Estaciones",
        "duracion_min": "Duración real",
        "prediction": "Duración predicha"
    }
)

st.dataframe(
    tabla.head(100),
    use_container_width=True,
    hide_index=True
)
