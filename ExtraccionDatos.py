import cv2
import numpy as np

cap = cv2.VideoCapture(0)  # 0 para la cámara predeterminada

# Verificar si la cámara se abre correctamente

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
    
    # Mostrar el resultado en el cuadro
    cv2.putText(frame, f"{mean_color_np}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # === 8. Dibujar la región central en la imagen (opcional) ===
    cv2.rectangle(frame, (cx1, cy1), (cx2, cy2), (0, 255, 0), 2)
    
    # Mostrar la imagen en tiempo real
    cv2.imshow("Color", frame)
    
    key = cv2.waitKey(1)

    if key & 0xFF == ord('5'):
        print(mean_color_np)

    # Salir del bucle si se presiona la tecla 'q'
    if key & 0xFF == ord('0'):
        break

# === 9. Liberar la cámara y cerrar las ventanas ===
cap.release()
cv2.destroyAllWindows()