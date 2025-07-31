import cv2
import numpy as np
import pickle

# === 1. Cargar el modelo KNN guardado ===
with open('knn_model.pkl', 'rb') as f:
    knn = pickle.load(f)

# === 2. Configurar la captura de video ===
cap = cv2.VideoCapture(0)  # 0 para la cámara predeterminada

# Verificar si la cámara se abre correctamente
if not cap.isOpened():
    print("Error al acceder a la cámara.")
    exit()

# === 3. Bucle para procesamiento en tiempo real ===
while True:
    # Leer un frame de la cámara
    ret, frame = cap.read()
    
    if not ret:
        print("Error al capturar el frame.")
        break
    
    # Obtener el tamaño de la imagen (para centrar la región)
    h, w, _ = frame.shape
    
    # === 4. Convertir la imagen de BGR a HSV ===
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # === 5. Definir región central (por ejemplo, 40% central) ===
    cx1, cy1 = int(w * 0.4), int(h * 0.4)
    cx2, cy2 = int(w * 0.5), int(h * 0.5)
    central_region = hsv_frame[cy1:cy2, cx1:cx2]
    
    # === 6. Calcular el color promedio de la región central ===
    mean_color = cv2.mean(central_region)[:3]  # HSV
    mean_color_np = np.array([mean_color], dtype=np.uint8)
    
    # === 7. Predecir el color utilizando el modelo KNN ===
    predicted_color = knn.predict(mean_color_np)
    
    # Mostrar el resultado en el cuadro
    cv2.putText(frame, f"Color detectado: {predicted_color[0]}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # === 8. Dibujar la región central en la imagen (opcional) ===
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 255, 0), 2)
    
    # Mostrar la imagen en tiempo real
    cv2.imshow("Detecciom de Color", frame)
    
    # Salir del bucle si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# === 9. Liberar la cámara y cerrar las ventanas ===
cap.release()
cv2.destroyAllWindows()