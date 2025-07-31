import cv2
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier

# === 1. Definir datos de entrenamiento ===

# Definir colores de entrenamiento en HSV (ejemplo: color promedio de fichas)
# (Hue, Saturation, Value)
X_train = np.array([
    [36, 30, 181],    # blanco
    [61, 158, 211],   # verde
    [5, 198, 254],   # rojo
    [28, 157, 203],  # amarillo
    [99, 194, 176],  # azul
    [14, 200, 255]  # Naranja
], dtype=np.uint8)

# Etiquetas correspondientes
y_train = ['blanco', 'verde', 'rojo', 'amarillo', 'azul', 'naranja']

# Crear y entrenar el clasificador KNN
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(X_train, y_train)

# === 2. Guardar el modelo entrenado en un archivo Pickle ===
with open('knn_model.pkl', 'wb') as f:
    pickle.dump(knn, f)

print("Modelo KNN entrenado y guardado en 'knn_model.pkl'")
