# Análisis y predicción de la duración de viajes del Metrobús usando Apache Spark

## Descripción

Este proyecto implementa un pipeline de Big Data para analizar los horarios programados del Metrobús de la Ciudad de México.

El sistema utiliza Apache Spark para procesar más de un millón de registros, calcular la duración de los viajes, realizar un análisis exploratorio y entrenar un modelo predictivo con Spark ML.

Los resultados se almacenan en formato Parquet y se presentan mediante un dashboard desarrollado con Streamlit.

## Objetivo

Analizar los viajes programados del Metrobús y crear un modelo que prediga su duración utilizando las siguientes características:

* Línea del Metrobús.
* Hora de inicio.
* Cantidad de estaciones.

El modelo predice la duración programada del viaje. El dataset no contiene retrasos en tiempo real ni información de pasajeros.

## Dataset

Se utilizaron archivos en formato GTFS del Metrobús de la Ciudad de México.

Archivos utilizados:

* `routes.txt`: información de rutas y líneas.
* `trips.txt`: relación entre viajes y rutas.
* `stop_times.txt`: horarios y secuencia de estaciones.
* `stops.txt`: información de las estaciones.

Cantidad de registros procesados:

| Archivo        | Registros |
| -------------- | --------: |
| routes.txt     |        87 |
| trips.txt      |    38,079 |
| stop_times.txt | 1,064,476 |
| stops.txt      |       374 |

## Tecnologías utilizadas

* Python
* Apache Spark
* PySpark
* Spark ML
* Parquet
* Pandas
* Streamlit
* Git y GitHub

## Arquitectura

```text
Archivos GTFS
     |
     v
Lectura con PySpark
     |
     v
Limpieza y unión de datos
     |
     v
Cálculo de duración por viaje
     |
     v
Almacenamiento en Parquet
     |
     v
Modelo Random Forest con Spark ML
     |
     v
Resultados en CSV
     |
     v
Dashboard con Streamlit
```

## Estructura del proyecto

```text
Proyecto_BigData_Metrobus/
|
├── data/
│   ├── raw/
│   │   ├── routes.txt
│   │   ├── trips.txt
│   │   ├── stop_times.txt
│   │   └── stops.txt
│   └── processed/
|
├── src/
│   └── pipeline.py
|
├── dashboard/
│   └── app.py
|
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Procesamiento realizado

El archivo `pipeline.py` realiza las siguientes operaciones:

1. Lee los archivos GTFS con PySpark.
2. Convierte los horarios a segundos.
3. Agrupa los registros por viaje.
4. Obtiene la hora inicial y final.
5. Calcula la duración del viaje.
6. Cuenta la cantidad de estaciones.
7. Une los viajes con las rutas.
8. Guarda los datos procesados en formato Parquet.
9. Genera resultados para el análisis exploratorio.
10. Entrena y evalúa un modelo Random Forest.

## Análisis exploratorio

El pipeline genera los siguientes análisis:

* Cantidad de viajes por línea.
* Duración promedio por línea.
* Salidas programadas por hora.
* Promedio de estaciones por línea.

## Modelo predictivo

Se utilizó el algoritmo `RandomForestRegressor` de Spark ML.

Variables de entrada:

* Línea.
* Hora de inicio.
* Cantidad de estaciones.

Variable objetivo:

* Duración del viaje en minutos.

Los datos se dividieron de la siguiente manera:

* 80 % para entrenamiento.
* 20 % para prueba.

## Resultados del modelo

Las métricas obtenidas fueron:

| Métrica |      Resultado |
| ------- | -------------: |
| MAE     | 4.8282 minutos |
| RMSE    | 6.9248 minutos |
| R²      |         0.8536 |

El valor de R² indica que el modelo explica aproximadamente el 85.36 % de la variación de la duración de los viajes.

El MAE indica que el error promedio del modelo es de aproximadamente 4.83 minutos.

## Requisitos

* Java 17
* Python 3.10 o superior
* Apache Spark mediante PySpark

## Instalación

Clonar el repositorio:

```bash
git clone https://github.com/Venku11/Proyecto_Analisis_y_prediccion_de_la_duraci-n_de_viajes_del_Metrobis_usando_Apache_Spark.git
```

Entrar en la carpeta:

```bash
cd Proyecto_Analisis_y_prediccion_de_la_duraci-n_de_viajes_del_Metrobis_usando_Apache_Spark
```

Crear un entorno virtual:

```bash
python3 -m venv .venv
```

Activar el entorno:

```bash
source .venv/bin/activate
```

Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

Configurar Java 17:

```bash
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
export PATH="$JAVA_HOME/bin:$PATH"
```

## Ejecución del pipeline

Desde la carpeta principal del proyecto:

```bash
spark-submit src/pipeline.py
```

Al finalizar se generan:

```text
data/processed/viajes_metrobus.parquet
results/
```

La carpeta `results` contiene:

* Métricas del modelo.
* Predicciones.
* Viajes por línea.
* Duración promedio por línea.
* Salidas por hora.
* Promedio de estaciones por línea.
* Resumen general.

## Ejecución del dashboard

Después de ejecutar el pipeline:

```bash
streamlit run dashboard/app.py
```

Abrir en el navegador:

```text
http://localhost:8501
```

El dashboard muestra:

* Total de viajes.
* Total de estaciones.
* Total de líneas.
* Duración promedio.
* Gráficas del análisis exploratorio.
* Métricas del modelo.
* Comparación entre duración real y predicha.
* Tabla de predicciones.

## Conclusiones

Apache Spark permitió procesar más de un millón de registros de horarios del Metrobús de manera eficiente.

El análisis mostró diferencias en la cantidad de viajes, duración y número de estaciones entre las siete líneas.

El modelo Random Forest obtuvo un R² de 0.8536 y un error promedio de aproximadamente 4.83 minutos, por lo que logró realizar predicciones adecuadas de la duración programada de los viajes.

## Trabajo futuro

Como mejoras futuras se podrían incorporar:

* Datos de tráfico en tiempo real.
* Retrasos reales de las unidades.
* Condiciones meteorológicas.
* Información sobre afluencia de pasajeros.
* Comparación con otros modelos de Spark ML.

## Autor

Daniel Alejandro Ramírez Hernández-
Andre Michel Marin Espinoza-
Marcos Rodolfo Macías Mondragón
