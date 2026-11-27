# SAMUEL MARTINEZ NC 0096
# EJEMPLO 1: Predicción de GOLES a partir de TIROS A PUERTA
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 jugadores)
# Tiros a puerta en una temporada (entre 10 y 90)
np.random.seed(42)  # Para que los resultados sean siempre iguales
tiros_a_puerta = np.random.randint(10, 91, 20)

# Goles generados con una fórmula + ruido realista
# Fórmula base: aprox. 1 gol cada 3 tiros a puerta (0.32) + margen de error
goles = np.round(0.32 * tiros_a_puerta + np.random.normal(0, 2, 20))
goles = np.clip(goles, 0, None)  # Evita que salgan goles negativos

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Tiros_a_puerta': tiros_a_puerta,
    'Goles': goles
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (tiros a puerta), y = salida (goles)
X = datos[['Tiros_a_puerta']]   # debe ser matriz (con doble corchete)
y = datos['Goles']              # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Goles = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Tiros_a_puerta")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevos_tiros = np.array([[55]])  # jugador con 55 tiros a puerta
goles_predichos = modelo.predict(nuevos_tiros)
print(f"\n⚽ Para un jugador con 55 tiros a puerta, los goles predichos son: {goles_predichos[0]:.2f}")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Tiros_a_puerta'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Tiros_a_puerta'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(10, 90, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(55, goles_predichos, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('⚽ Predicción de Goles a partir de Tiros a Puerta 0096', fontsize=14, fontweight='bold')
plt.xlabel('Tiros a puerta en la temporada')
plt.ylabel('Goles anotados')
plt.legend()
plt.tight_layout()
plt.show()
print("SAMUEL MARTINEZ NC 0096")