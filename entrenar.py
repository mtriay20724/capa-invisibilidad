# FASE 5 - Paso 2: entrenar tu propio modelo con los datos grabados
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

NOMBRES = ["puno", "abierta", "otro"]

datos = np.loadtxt("datos_gestos.csv", delimiter=",")
X = datos[:, :-1]            # los 42 números de cada ejemplo
y = datos[:, -1].astype(int) # la etiqueta: 0, 1 o 2
print("Ejemplos por clase:", np.bincount(y, minlength=3))

# Separamos: 80 % para aprender, 20 % para examinar al modelo
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Una red neuronal pequeña: 2 capas ocultas de 64 y 32 neuronas
modelo = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
print("Precisión en el examen:", round(accuracy_score(y_test, pred) * 100, 1), "%")
print("Matriz de confusión (filas = real, columnas = predicho):")
print(confusion_matrix(y_test, pred, labels=[0, 1, 2]))

joblib.dump(modelo, "modelo_gesto.pkl")
print("Modelo guardado en modelo_gesto.pkl")