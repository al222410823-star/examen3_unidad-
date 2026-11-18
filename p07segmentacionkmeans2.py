# ================================================================
# PROYECTO: SMARTACADEMY
# PRACTICA 07: SEGMENTACION DE ESTUDIANTES MEDIANTE K-MEANS
# ARCHIVO: p07segmentacion_kmeans.py
#
# OBJETIVO:
# Implementar un algoritmo K-Means para identificar grupos de estudiantes 
# con características académicas similares, utilizando técnicas de 
# agrupamiento (clustering), escalamiento de variables, selección del 
# número de grupos e interpretación de resultados.

# Caso de estudio:
# SmartAcademy ha recopilado información de 500 estudiantes. 
# La institución desea identificar perfiles académicos para diseñar estrategias de acompañamiento.
# ================================================================

# ================================================================
# 1. IMPORTAR LAS BIBLIOTECAS
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# StandardScaler permite estandarizar las variables.
from sklearn.preprocessing import StandardScaler

# KMeans es el algoritmo de agrupamiento.
from sklearn.cluster import KMeans

# silhouette_score permite evaluar la calidad de los grupos.
from sklearn.metrics import silhouette_score


# ================================================================
# 2. CONFIGURAR LA GENERACION DE DATOS
# ================================================================

# Utilizamos una semilla para que los resultados sean reproducibles.
rng = np.random.default_rng(42)

# Definimos la cantidad de estudiantes por perfil simulado.
cantidad_estudiantes = [180, 170, 150]

# ------------------------------------------------
# Perfil simulado 1: estudiantes con alto compromiso
# ------------------------------------------------

perfil_alto = np.column_stack([
    rng.normal(8.0, 1.0, cantidad_estudiantes[0]),
    rng.normal(92, 5, cantidad_estudiantes[0]),
    rng.normal(27, 2, cantidad_estudiantes[0]),
    rng.normal(90, 6, cantidad_estudiantes[0])
])

# ------------------------------------------------
# Perfil simulado 2: estudiantes con compromiso medio
# ------------------------------------------------

perfil_medio = np.column_stack([
    rng.normal(5.0, 1.0, cantidad_estudiantes[1]),
    rng.normal(75, 7, cantidad_estudiantes[1]),
    rng.normal(20, 3, cantidad_estudiantes[1]),
    rng.normal(65, 8, cantidad_estudiantes[1])
])

# ------------------------------------------------
# Perfil simulado 3: estudiantes que requieren apoyo
# ------------------------------------------------

perfil_bajo = np.column_stack([
    rng.normal(2.5, 1.0, cantidad_estudiantes[2]),
    rng.normal(55, 8, cantidad_estudiantes[2]),
    rng.normal(12, 4, cantidad_estudiantes[2]),
    rng.normal(40, 10, cantidad_estudiantes[2])
])


# ================================================================
# 3. UNIFICAR LOS REGISTROS
# ================================================================

datos = np.vstack([
    perfil_alto,
    perfil_medio,
    perfil_bajo
])

# Mezclamos los registros para evitar orden previo.
rng.shuffle(datos)


# ================================================================
# 4. CREAR EL DATAFRAME
# ================================================================

df = pd.DataFrame(
    datos,
    columns=[
        "horas_estudio",
        "asistencia",
        "actividades",
        "participacion"
    ]
)

# ------------------------------------------------
# 4.1 Ajustar los valores a rangos realistas
# ------------------------------------------------

df["horas_estudio"] = df["horas_estudio"].clip(0, 12)
df["asistencia"] = df["asistencia"].clip(0, 100)
df["actividades"] = df["actividades"].clip(0, 30)
df["participacion"] = df["participacion"].clip(0, 100)


# ================================================================
# 5. EXPLORAR LOS DATOS
# ================================================================

print("\n==========================================")
print("1. DATOS GENERADOS")
print("==========================================")

print(df.head(10))

print("\nCantidad de estudiantes:")
print(len(df))

print("\nInformacion estadistica:")
print(df.describe().round(2))


# ================================================================
# 6. SELECCIONAR LAS VARIABLES
# ================================================================

X = df[
    [
        "horas_estudio",
        "asistencia",
        "actividades",
        "participacion"
    ]
]


# ================================================================
# 7. ESCALAR LOS DATOS
# ================================================================

escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)

print("\n==========================================")
print("2. DATOS ESCALADOS")
print("==========================================")

print("Media aproximada de las variables:")
print(X_escalado.mean(axis=0).round(2))

print("\nDesviacion estandar aproximada:")
print(X_escalado.std(axis=0).round(2))


# ================================================================
# 8. METODO DEL CODO (ELBOW METHOD)
# ================================================================

valores_k = range(1, 9)
inercias = []

for k in valores_k:
    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )
    modelo.fit(X_escalado)
    inercias.append(modelo.inertia_)
    print(f"K={k} | Inercia={modelo.inertia_:.2f}")

# ------------------------------------------------
# 8.1 Graficar el metodo del codo
# ------------------------------------------------

plt.figure(figsize=(9, 5))
plt.plot(
    list(valores_k),
    inercias,
    marker="o",
    linewidth=2
)
plt.title("SmartAcademy - Metodo del codo")
plt.xlabel("Cantidad de grupos (K)")
plt.ylabel("Inercia (WCSS)")
plt.xticks(list(valores_k))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("p07_metodo_del_codo.png", dpi=300)
plt.show()


# ================================================================
# 9. EVALUAR LOS GRUPOS CON SILHOUETTE SCORE
# ================================================================

resultados_silhouette = []

for k in range(2, 9):
    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )
    etiquetas = modelo.fit_predict(X_escalado)
    puntuacion = silhouette_score(
        X_escalado,
        etiquetas
    )
    resultados_silhouette.append(puntuacion)
    print(f"K={k} | Silhouette Score={puntuacion:.4f}")

# ------------------------------------------------
# 9.1 Graficar los resultados
# ------------------------------------------------

plt.figure(figsize=(9, 5))
plt.plot(
    list(range(2, 9)),
    resultados_silhouette,
    marker="o",
    linewidth=2
)
plt.title("SmartAcademy - Evaluacion Silhouette")
plt.xlabel("Cantidad de grupos (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(range(2, 9)))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("p07_silhouette.png", dpi=300)
plt.show()


# ================================================================
# 10. ENTRENAR EL MODELO FINAL
# ================================================================

K_FINAL = 3

modelo_final = KMeans(
    n_clusters=K_FINAL,
    random_state=42,
    n_init=20
)

df["cluster"] = modelo_final.fit_predict(X_escalado)


# ================================================================
# 11. INTERPRETAR LOS GRUPOS
# ================================================================

print("\n==========================================")
print("3. CANTIDAD DE ESTUDIANTES POR GRUPO")
print("==========================================")

print(df["cluster"].value_counts().sort_index())

# ------------------------------------------------
# 11.1 Calcular los perfiles promedio
# ------------------------------------------------

perfiles = df.groupby("cluster")[
    [
        "horas_estudio",
        "asistencia",
        "actividades",
        "participacion"
    ]
].mean().round(2)

print("\n==========================================")
print("4. PERFIL ACADEMICO DE CADA GRUPO")
print("==========================================")

print(perfiles)

# ------------------------------------------------
# 11.2 Asignar nombres descriptivos a los grupos
# ------------------------------------------------

orden = perfiles["horas_estudio"].sort_values().index.tolist()
nombres = [
    "Requiere acompanamiento",
    "Compromiso intermedio",
    "Alto compromiso"
]

mapa_nombres = {
    cluster: nombre
    for cluster, nombre in zip(orden, nombres)
}

df["perfil"] = df["cluster"].map(mapa_nombres)

print("\n==========================================")
print("5. INTERPRETACION DE LOS PERFILES")
print("==========================================")

print(
    df[
        [
            "horas_estudio",
            "asistencia",
            "actividades",
            "participacion",
            "cluster",
            "perfil"
        ]
    ].head(15)
)


# ================================================================
# 12. VISUALIZAR LOS GRUPOS
# ================================================================

plt.figure(figsize=(10, 6))

for cluster in sorted(df["cluster"].unique()):
    datos_cluster = df[df["cluster"] == cluster]
    plt.scatter(
        datos_cluster["horas_estudio"],
        datos_cluster["asistencia"],
        label=mapa_nombres[cluster],
        alpha=0.65
    )

# ------------------------------------------------
# 12.1 Recuperar los centroides a escala original
# ------------------------------------------------

centroides_originales = escalador.inverse_transform(
    modelo_final.cluster_centers_
)

centroides_df = pd.DataFrame(
    centroides_originales,
    columns=X.columns
)

# ------------------------------------------------
# 12.2 Mostrar los centroides en la grafica
# ------------------------------------------------

plt.scatter(
    centroides_df["horas_estudio"],
    centroides_df["asistencia"],
    marker="X",
    s=250,
    edgecolor="black",
    linewidth=1.5,
    label="Centroides"
)

plt.title("SmartAcademy - Segmentacion de estudiantes")
plt.xlabel("Horas de estudio")
plt.ylabel("Asistencia (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("p07_segmentacion_estudiantes.png", dpi=300)
plt.show()


# ================================================================
# 13. MOSTRAR LOS CENTROIDES
# ================================================================

print("\n==========================================")
print("6. CENTROIDES EN ESCALA ORIGINAL")
print("==========================================")

print(centroides_df.round(2))


# ================================================================
# 14. EVALUAR EL MODELO FINAL
# ================================================================

silhouette_final = silhouette_score(
    X_escalado,
    df["cluster"]
)

print("\n==========================================")
print("7. EVALUACION FINAL DEL MODELO")
print("==========================================")

print("Numero de grupos:", K_FINAL)
print("Inercia final:", round(modelo_final.inertia_, 2))
print("Silhouette Score:", round(silhouette_final, 4))


# ================================================================
# 15. EXPORTAR LOS RESULTADOS
# ================================================================

df.to_csv(
    "p07_estudiantes_segmentados.csv",
    index=False,
    encoding="utf-8-sig"
)

perfiles.to_csv(
    "p07_perfiles_academicos.csv",
    encoding="utf-8-sig"
)


# ================================================================
# 16. MENSAJE FINAL
# ================================================================

print("\n==========================================")
print("PRACTICA 07 FINALIZADA")
print("==========================================")

print("Archivos generados:")
print("1. p07_metodo_del_codo.png")
print("2. p07_silhouette.png")
print("3. p07_segmentacion_estudiantes.png")
print("4. p07_estudiantes_segmentados.csv")
print("5. p07_perfiles_academicos.csv")

print("\nSmartAcademy ha segmentado a sus estudiantes.")
print("El proceso se realizo mediante aprendizaje no supervisado.")
print("==========================================")