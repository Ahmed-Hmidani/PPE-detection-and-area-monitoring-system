"""
PHASE 1 - Test de la chaîne : webcam -> YOLO -> affichage.
Usage :
    python test_webcam.py              # webcam
    python test_webcam.py demo.mp4     # fichier vidéo
Touche 'q' pour quitter.
"""
import sys
import time

import cv2
from ultralytics import YOLO

# yolov8n.pt est téléchargé automatiquement au premier lancement (internet requis).
# Il détecte des objets du quotidien (personne, chaise, sac...), pas encore les EPI.
model = YOLO("yolov8n.pt")


def ouvrir_source():
    if len(sys.argv) > 1:                       # fichier vidéo donné en argument
        return cv2.VideoCapture(sys.argv[1])
    for numero in (0, 1):                       # essaie la webcam 0, puis la 1
        cap = cv2.VideoCapture(numero, cv2.CAP_DSHOW)   # CAP_DSHOW : plus rapide sous Windows
        if cap.isOpened():
            print(f"Webcam trouvée (numéro {numero}).")
            return cap
        cap.release()
    return cv2.VideoCapture(0)


cap = ouvrir_source()
if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam ou la vidéo.")
    sys.exit(1)

print("Appuyez sur 'q' dans la fenêtre vidéo pour quitter.")
temps_precedent = time.time()

while True:
    ret, frame = cap.read()          # ret = lecture réussie ? ; frame = l'image
    if not ret:
        print("Fin de la vidéo ou flux interrompu.")
        break

    # YOLO analyse l'image ; results.plot() dessine les boîtes et les noms
    results = model(frame, verbose=False)[0]
    image = results.plot()

    # Affichage des images par seconde (FPS)
    maintenant = time.time()
    fps = 1 / (maintenant - temps_precedent) if maintenant > temps_precedent else 0
    temps_precedent = maintenant
    cv2.putText(image, f"FPS : {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Test YOLO - Phase 1", image)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()