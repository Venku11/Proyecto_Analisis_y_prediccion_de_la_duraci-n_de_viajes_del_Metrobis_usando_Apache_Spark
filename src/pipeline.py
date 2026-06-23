from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator


# Crear la sesion de Spark
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("ProyectoBigDataMetrobus")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\nIniciando pipeline del Metrobus...")


# --------------------------------------------------
# 1. LECTURA DE LOS ARCHIVOS
# --------------------------------------------------

routes = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/raw/routes.txt")
)

trips = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/raw/trips.txt")
)

stop_times = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/raw/stop_times.txt")
)

stops = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv("data/raw/stops.txt")
)

print("Archivos leidos correctamente.")
print("Rutas:", routes.count())
print("Viajes:", trips.count())
print("Horarios:", stop_times.count())
print("Estaciones:", stops.count())


# --------------------------------------------------
# 2. CONVERSION DE HORARIOS
# --------------------------------------------------

# Separar la hora en horas, minutos y segundos
partes_hora = F.split(F.col("arrival_time"), ":")

stop_times_limpio = (
    stop_times
    .filter(F.col("arrival_time").isNotNull())
    .withColumn(
        "hora_segundos",
        partes_hora.getItem(0).cast("int") * 3600
        + partes_hora.getItem(1).cast("int") * 60
        + partes_hora.getItem(2).cast("int")
    )
)


# --------------------------------------------------
# 3. AGRUPACION POR VIAJE
# --------------------------------------------------

viajes_resumen = (
    stop_times_limpio
    .groupBy("trip_id")
    .agg(
        F.min("hora_segundos").alias("hora_inicio_segundos"),
        F.max("hora_segundos").alias("hora_fin_segundos"),
        F.count("stop_id").alias("cantidad_estaciones")
    )
    .withColumn(
        "duracion_min",
        F.round(
            (
                F.col("hora_fin_segundos")
                - F.col("hora_inicio_segundos")
            ) / 60,
            2
        )
    )
    .withColumn(
        "hora_inicio",
        F.pmod(
            F.floor(F.col("hora_inicio_segundos") / 3600),
            F.lit(24)
        ).cast("int")
    )
)


# --------------------------------------------------
# 4. UNION DE LOS ARCHIVOS
# --------------------------------------------------

trips_seleccionado = trips.select(
    "trip_id",
    "route_id",
    "direction_id"
)

routes_seleccionado = routes.select(
    "route_id",
    "route_short_name",
    "route_long_name"
)

viajes = (
    viajes_resumen
    .join(trips_seleccionado, "trip_id", "inner")
    .join(routes_seleccionado, "route_id", "inner")
    .withColumn(
        "route_short_name",
        F.col("route_short_name").cast("string")
    )
    .filter(F.col("route_short_name").isNotNull())
    .filter(F.col("duracion_min") > 0)
    .filter(F.col("cantidad_estaciones") >= 2)
    .select(
        "trip_id",
        "route_id",
        "route_short_name",
        "route_long_name",
        "direction_id",
        "hora_inicio",
        "cantidad_estaciones",
        "duracion_min"
    )
)

viajes.cache()

total_viajes = viajes.count()

print("\nProcesamiento terminado.")
print("Viajes procesados:", total_viajes)

viajes.show(10, truncate=False)


# --------------------------------------------------
# 5. ALMACENAMIENTO EN PARQUET
# --------------------------------------------------

viajes.write \
    .mode("overwrite") \
    .parquet("data/processed/viajes_metrobus.parquet")

print("Datos guardados en formato Parquet.")


# --------------------------------------------------
# 6. ANALISIS EXPLORATORIO
# --------------------------------------------------

viajes_por_linea = (
    viajes
    .groupBy("route_short_name")
    .agg(
        F.count("*").alias("total_viajes")
    )
    .orderBy("route_short_name")
)

duracion_por_linea = (
    viajes
    .groupBy("route_short_name")
    .agg(
        F.round(
            F.avg("duracion_min"),
            2
        ).alias("duracion_promedio")
    )
    .orderBy("route_short_name")
)

salidas_por_hora = (
    viajes
    .groupBy("hora_inicio")
    .agg(
        F.count("*").alias("total_salidas")
    )
    .orderBy("hora_inicio")
)

estaciones_por_linea = (
    viajes
    .groupBy("route_short_name")
    .agg(
        F.round(
            F.avg("cantidad_estaciones"),
            2
        ).alias("promedio_estaciones")
    )
    .orderBy("route_short_name")
)

print("\nViajes por linea:")
viajes_por_linea.show()

print("Duracion promedio por linea:")
duracion_por_linea.show()

print("Salidas por hora:")
salidas_por_hora.show(24)

print("Promedio de estaciones por linea:")
estaciones_por_linea.show()


# Guardar resultados para el dashboard
viajes_por_linea.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/viajes_por_linea")

duracion_por_linea.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/duracion_por_linea")

salidas_por_hora.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/salidas_por_hora")

estaciones_por_linea.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/estaciones_por_linea")


# --------------------------------------------------
# 7. PREPARACION DEL MODELO
# --------------------------------------------------

indexador_linea = StringIndexer(
    inputCol="route_short_name",
    outputCol="linea_index",
    handleInvalid="keep"
)

ensamblador = VectorAssembler(
    inputCols=[
        "linea_index",
        "hora_inicio",
        "cantidad_estaciones"
    ],
    outputCol="features"
)

random_forest = RandomForestRegressor(
    featuresCol="features",
    labelCol="duracion_min",
    predictionCol="prediction",
    numTrees=30,
    maxDepth=8,
    seed=42
)

pipeline_modelo = Pipeline(
    stages=[
        indexador_linea,
        ensamblador,
        random_forest
    ]
)


# --------------------------------------------------
# 8. ENTRENAMIENTO Y PREDICCION
# --------------------------------------------------

entrenamiento, prueba = viajes.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("\nRegistros de entrenamiento:", entrenamiento.count())
print("Registros de prueba:", prueba.count())

modelo = pipeline_modelo.fit(entrenamiento)

predicciones = modelo.transform(prueba)

predicciones.select(
    "route_short_name",
    "hora_inicio",
    "cantidad_estaciones",
    "duracion_min",
    "prediction"
).show(10)


# --------------------------------------------------
# 9. EVALUACION DEL MODELO
# --------------------------------------------------

evaluador_rmse = RegressionEvaluator(
    labelCol="duracion_min",
    predictionCol="prediction",
    metricName="rmse"
)

evaluador_mae = RegressionEvaluator(
    labelCol="duracion_min",
    predictionCol="prediction",
    metricName="mae"
)

evaluador_r2 = RegressionEvaluator(
    labelCol="duracion_min",
    predictionCol="prediction",
    metricName="r2"
)

rmse = evaluador_rmse.evaluate(predicciones)
mae = evaluador_mae.evaluate(predicciones)
r2 = evaluador_r2.evaluate(predicciones)

print("\nMetricas del modelo")
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))
print("R2:", round(r2, 4))


# --------------------------------------------------
# 10. GUARDAR METRICAS Y PREDICCIONES
# --------------------------------------------------

metricas = spark.createDataFrame(
    [
        ("RMSE", float(rmse)),
        ("MAE", float(mae)),
        ("R2", float(r2))
    ],
    ["metrica", "valor"]
)

metricas.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/metricas")

predicciones.select(
    "route_short_name",
    "hora_inicio",
    "cantidad_estaciones",
    "duracion_min",
    F.round("prediction", 2).alias("prediction")
).coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/predicciones")


# Crear resumen general
total_estaciones = stops.select("stop_id").distinct().count()

total_lineas = (
    viajes
    .select("route_short_name")
    .distinct()
    .count()
)

duracion_promedio = (
    viajes
    .agg(F.avg("duracion_min"))
    .first()[0]
)

resumen = spark.createDataFrame(
    [
        (
            int(total_viajes),
            int(total_estaciones),
            int(total_lineas),
            float(duracion_promedio)
        )
    ],
    [
        "total_viajes",
        "total_estaciones",
        "total_lineas",
        "duracion_promedio"
    ]
)

resumen.coalesce(1).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv("results/resumen")


viajes.unpersist()
spark.stop()

print("\nPipeline terminado correctamente.")
print("Datos procesados: data/processed/viajes_metrobus.parquet")
print("Resultados: results/")
