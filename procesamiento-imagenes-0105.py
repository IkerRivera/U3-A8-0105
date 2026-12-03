# Iker Montoya NC 0105
import cv2
import numpy as np
import math
print("Iker Montoya NC 0105")
# ==========================================
# 1. CARGA DE IMÁGENES Y LOS 3 CANALES (BGR)
# ==========================================
img = cv2.imread('simone 2.jpg', cv2.IMREAD_COLOR)
img_gris = cv2.imread('simone 2.jpg', cv2.IMREAD_GRAYSCALE)

if img is None or img_gris is None:
    print("Error: No se pudo cargar 'simone 2.jpg'. Verifica que esté en la carpeta.")
else:
    face_orig = img.copy()

    # Canal Azul
    img_azul = face_orig.copy()
    img_azul[:, :, 1] = 0
    img_azul[:, :, 2] = 0

    # Canal Verde
    img_verde = face_orig.copy()
    img_verde[:, :, 0] = 0
    img_verde[:, :, 2] = 0

    # Canal Rojo
    img_rojo = face_orig.copy()
    img_rojo[:, :, 0] = 0
    img_rojo[:, :, 1] = 0

    # ==========================================
    # 2. DETECCIÓN DE ROSTRO COMPLETO Y OJOS
    # ==========================================
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

    alto, ancho, _ = face_orig.shape
    faces_detected = face_cascade.detectMultiScale(face_orig, scaleFactor=1.1, minNeighbors=5)

    if len(faces_detected) > 0:
        (fx, fy, fw, fh) = faces_detected[0]
        x = max(0, int(fx - fw * 0.45))
        y = max(0, int(fy - fh * 0.42))
        w = min(ancho - x, int(fw * 1.32))
        h = min(alto - y, int(fh * 1.55))
    else:
        x = int(ancho * 0.19)
        y = int(alto * 0.08)
        w = int(ancho * 0.34)
        h = int(alto * 0.65)

    # VENTANA 6: Cuadro verde de la cara
    img_solo_cara = face_orig.copy()
    cv2.rectangle(img_solo_cara, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # VENTANA 7: Cuadro verde y cuadros blancos en los ojos
    img_cara_y_ojos = img_solo_cara.copy()

    ojos_referencia = [
        (int(ancho * 0.365), int(alto * 0.405), int(ancho * 0.060), int(alto * 0.085)),
        (int(ancho * 0.435), int(alto * 0.415), int(ancho * 0.055), int(alto * 0.075))
    ]

    centros_ojos = []
    for (ox, oy, ow, oh) in ojos_referencia:
        cv2.rectangle(img_cara_y_ojos, (ox, oy), (ox + ow, oy + oh), (255, 255, 255), 2)
        centros_ojos.append((ox + ow // 2, oy + oh // 2))

    # ==========================================
    # 3. ENDEREZAR LA IMAGEN (ROTACIÓN)
    # ==========================================
    centros_ojos.sort(key=lambda punto: punto[0])
    ojo_izq, ojo_der = centros_ojos[0], centros_ojos[1]

    dx = ojo_der[0] - ojo_izq[0]
    dy = ojo_der[1] - ojo_izq[1]
    angle = math.degrees(math.atan2(dy, dx))

    rows, cols = face_orig.shape[:2]
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
    img_rotated = cv2.warpAffine(face_orig, M, (cols, rows))

    # ==========================================
    # 4. VISUALIZACIÓN DE PADDING Y RECORTE
    # ==========================================
    p = 25

    img_padding_demo = img_rotated.copy()
    cv2.rectangle(img_padding_demo, (x, y), (x + w, y + h), (0, 255, 0), 1)
    cv2.rectangle(img_padding_demo, (x - p + 1, y - p + 1), (x + w + p, y + h + p), (0, 255, 0), 1)

    crop = img_rotated[y - p + 1:y + h + p, x - p + 1:x + w + p]
    cv2.imwrite('crop.jpg', crop)

    # ==========================================
    # 5. REDIMENSIONAMIENTO Y NORMALIZACIÓN
    # ==========================================
    resized_img = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_LINEAR)
    norm_img = np.zeros((300, 300))
    norm_img = cv2.normalize(resized_img, norm_img, 0, 255, cv2.NORM_MINMAX)

    # ==========================================
    # MOSTRAR TODAS LAS VENTANAS
    # ==========================================
    cv2.imshow('Iker Montoya NC 0105 - 1. Original', face_orig)
    cv2.imshow('Iker Montoya NC 0105 - 2. Escala de Grises', img_gris)
    cv2.imshow('Iker Montoya NC 0105 - 3. Canal Azul', img_azul)
    cv2.imshow('Iker Montoya NC 0105 - 4. Canal Verde', img_verde)
    cv2.imshow('Iker Montoya NC 0105 - 5. Canal Rojo', img_rojo)
    cv2.imshow('Iker Montoya NC 0105 - 6. Solo Cuadro Verde (Cara)', img_solo_cara)
    cv2.imshow('Iker Montoya NC 0105 - 7. Ambos Cuadros (Cara y Ojos)', img_cara_y_ojos)
    cv2.imshow('Iker Montoya NC 0105 - 8. Enderezada (Rotada)', img_rotated)
    cv2.imshow('Iker Montoya NC 0105 - 9. Doble Cuadro Padding (p)', img_padding_demo)
    cv2.imshow('Iker Montoya NC 0105 - 10. Recorte Guardado (crop.jpg)', crop)
    cv2.imshow('Iker Montoya NC 0105 - 11. Redimensionada y Normalizada', norm_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Iker Montoya NC 0105")