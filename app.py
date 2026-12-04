"""
Serveur Flask : détection EPI avec un modèle qui connaît les classes d'absence
(helmet, vest, person, no-helmet, no-vest) + zone interdite dessinée à la souris
+ alerte + page web.

La caméra et la détection tournent dans deux threads séparés :
  - thread caméra    : lit la caméra en continu et affiche la vidéo (fluide)
  - thread détection : analyse la dernière image à son rythme

Usage :
    python app.py              # webcam
    python app.py demo.mp4     # vidéo (lue en boucle)
Puis ouvrir http://localhost:5000
"""
import os
import sys
import time
import threading
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, send_from_directory, request
from ultralytics import YOLO

# ----------------------------- RÉGLAGES -----------------------------
MODEL_PATH = "best(1).pt"
SOURCE = sys.argv[1] if len(sys.argv) > 1 else 1   # 0 = webcam, ou "demo.mp4"

# Qualité de la caméra (si la caméra ne supporte pas, elle garde sa valeur par défaut)
LARGEUR_CAMERA = 600
HAUTEUR_CAMERA = 480
QUALITE_JPEG = 85

# Taille de l'image analysée : plus petit = plus rapide, plus grand = plus précis
TAILLE_DETECTION = 480

# Noms des classes du modèle (la casse et les _ ou espaces sont ignorés)
CLASSE_PERSONNE = "person"
CLASSE_CASQUE = "helmet"
CLASSE_GILET = "vest"
CLASSE_SANS_CASQUE = "no-helmet"
CLASSE_SANS_GILET = "no-vest"

# Confiance minimale par classe (0 à 1). Montez un seuil si la classe se déclenche à tort,
# baissez-le si elle n'est pas détectée.
SEUILS = {
    CLASSE_PERSONNE: 0.40,
    CLASSE_CASQUE: 0.40,
    CLASSE_GILET: 0.40,
    CLASSE_SANS_CASQUE: 0.45,
    CLASSE_SANS_GILET: 0.45,
}
CONF_MIN_MODELE = min(SEUILS.values())

# Si une détection « avec » (helmet) et une détection « sans » (no-helmet) se chevauchent
# au même endroit, on garde la plus fiable. IOU_CONFLIT = degré de chevauchement (0 à 1).
IOU_CONFLIT = 0.40

# Si le modèle ne détecte pas bien les personnes, passez à True : yolov8n.pt s'en charge.
PERSONNE_VIA_COCO = False
TAILLE_DETECTION_PERSONNE = 320

# Vérification de la couleur du gilet (facultatif). Si activée, un « vest » sans assez de
# pixels fluo (jaune, vert fluo, orange) est traité comme « no-vest ».
VERIFIER_COULEUR_GILET = False
PART_COULEUR_MIN = 0.15
HSV_GILET_MIN = np.array([5, 140, 120])
HSV_GILET_MAX = np.array([50, 255, 255])

DELAI_ALERTE = 2.0           # secondes d'infraction continue avant l'alerte
TOLERANCE = 1.0              # secondes sans infraction avant réinitialisation
PAUSE_ENTRE_ALERTES = 15.0   # secondes minimum entre deux alertes
DUREE_BANNIERE = 3.0         # durée d'affichage de la bannière rouge
DUREE_VALIDITE_DESSINS = 1.5 # les cadres disparaissent si la détection n'a pas répondu
DOSSIER_PHOTOS = "alertes"

# Zone interdite (dessinée à la souris dans la page web)
LIBELLE_ZONE = "zone interdite"
COULEUR_ZONE = (0, 140, 255)   # orange (BGR)
# --------------------------------------------------------------------

LIBELLES = {CLASSE_SANS_CASQUE: "sans casque", CLASSE_SANS_GILET: "sans gilet"}
GRIS, VERT, ROUGE = (170, 170, 170), (0, 255, 0), (0, 0, 255)
BLEU_CLAIR, JAUNE = (255, 200, 0), (0, 255, 255)


def normaliser(nom):
    return str(nom).strip().lower().replace("_", "-").replace(" ", "-")


os.makedirs(DOSSIER_PHOTOS, exist_ok=True)
app = Flask(__name__)
model = YOLO(MODEL_PATH)
print("Classes du modèle :", model.names)
model_personne = YOLO("yolov8n.pt") if PERSONNE_VIA_COCO else None

noms_modele = {normaliser(n) for n in model.names.values()}
for requis in (CLASSE_CASQUE, CLASSE_GILET, CLASSE_SANS_CASQUE, CLASSE_SANS_GILET):
    if requis not in noms_modele:
        print(f"ATTENTION : la classe '{requis}' est introuvable dans le modèle "
              f"(classes trouvées : {sorted(noms_modele)}). Adaptez les CLASSE_* en haut du fichier.")

verrou = threading.Lock()
etat = {
    "jpeg": None, "jpeg_id": 0,
    "alerte": False, "alerte_id": 0, "nb_alertes": 0, "historique": [],
    "frame": None, "frame_id": 0,
    "dessins": [], "dessins_heure": 0.0,
    "zone": [],      # points du polygone, en coordonnées relatives [[x, y], ...]
}


def iou(a, b):
    """Chevauchement (0 à 1) entre deux boîtes (x1, y1, x2, y2)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aire = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / aire if aire > 0 else 0.0


def retirer_conflits(positifs, negatifs):
    """Garde un « sans » seulement s'il n'est pas contredit par un « avec » plus fiable au même endroit."""
    gardes = []
    for coords_n, conf_n in negatifs:
        contredit = any(iou(coords_n, coords_p) >= IOU_CONFLIT and conf_p >= conf_n
                        for coords_p, conf_p in positifs)
        if not contredit:
            gardes.append((coords_n, conf_n))
    return gardes


def centre_dans(coords, boite):
    cx, cy = (coords[0] + coords[2]) / 2, (coords[1] + coords[3]) / 2
    return boite[0] <= cx <= boite[2] and boite[1] <= cy <= boite[3]


def zone_en_pixels(shape):
    """Convertit la zone relative (0 à 1) en pixels pour l'image donnée."""
    h, w = shape[:2]
    with verrou:
        pts = list(etat["zone"])
    if len(pts) < 3:
        return None
    return np.array([[int(x * w), int(y * h)] for x, y in pts], np.int32)


def personne_dans_zone(coords, zone_px):
    """Vrai si les pieds de la personne (milieu du bas de la boîte) sont dans la zone."""
    x1, y1, x2, y2 = coords
    pieds = (float((x1 + x2) / 2), float(y2))
    return cv2.pointPolygonTest(zone_px, pieds, False) >= 0


def dessiner_zone(frame, zone_px):
    """Dessine la zone interdite (remplissage transparent + contour + texte)."""
    if zone_px is None:
        return
    calque = frame.copy()
    cv2.fillPoly(calque, [zone_px], COULEUR_ZONE)
    cv2.addWeighted(calque, 0.25, frame, 0.75, 0, frame)
    cv2.polylines(frame, [zone_px], True, COULEUR_ZONE, 2)
    x, y = zone_px[0]
    cv2.putText(frame, "ZONE INTERDITE", (int(x), max(int(y) - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COULEUR_ZONE, 2)


def part_couleur_gilet(frame, coords):
    x1, y1, x2, y2 = coords
    zone = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if zone.size == 0:
        return 0.0
    hsv = cv2.cvtColor(zone, cv2.COLOR_BGR2HSV)
    return float(cv2.inRange(hsv, HSV_GILET_MIN, HSV_GILET_MAX).mean()) / 255.0


def dessiner(frame, dessins):
    """Dessine les cadres : (x1, y1, x2, y2, couleur, épaisseur, texte, taille du texte)."""
    h = frame.shape[0]
    for (x1, y1, x2, y2, couleur, epaisseur, texte, taille) in dessins:
        cv2.rectangle(frame, (x1, y1), (x2, y2), couleur, epaisseur)
        pos = (x1, max(y1 - 10, 20)) if taille >= 0.7 else (x1, min(y2 + 18, h - 5))
        cv2.putText(frame, texte, pos, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, 2)


def ouvrir_camera():
    if isinstance(SOURCE, str):
        return cv2.VideoCapture(SOURCE)
    cap = None
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(SOURCE, cv2.CAP_DSHOW)
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(SOURCE)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR_CAMERA)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR_CAMERA)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def boucle_camera():
    cap = ouvrir_camera()
    if not cap.isOpened():
        print("Erreur : impossible d'ouvrir la source vidéo.")
        return
    print(f"Caméra ouverte : {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    pause_fichier = (1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0)) if isinstance(SOURCE, str) else 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            if isinstance(SOURCE, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("Erreur : flux vidéo interrompu.")
            break

        with verrou:
            etat["frame"] = frame
            etat["frame_id"] += 1
            dessins = etat["dessins"] if time.time() - etat["dessins_heure"] < DUREE_VALIDITE_DESSINS else []

        image = frame.copy()
        dessiner_zone(image, zone_en_pixels(image.shape))
        dessiner(image, dessins)
        ok, tampon = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITE_JPEG])
        if ok:
            with verrou:
                etat["jpeg"] = tampon.tobytes()
                etat["jpeg_id"] += 1
        if pause_fichier:
            time.sleep(pause_fichier)

    cap.release()


def analyser(frame):
    """Lance le modèle sur une image. Retourne (dessins, infractions)."""
    det = {c: [] for c in SEUILS}          # classe -> [(coords, confiance)]

    resultats = model(frame, conf=CONF_MIN_MODELE, imgsz=TAILLE_DETECTION, verbose=False)[0]
    for box in resultats.boxes:
        nom = normaliser(model.names[int(box.cls[0])])
        conf = float(box.conf[0])
        if nom in SEUILS and conf >= SEUILS[nom]:
            det[nom].append((tuple(map(int, box.xyxy[0])), conf))

    if PERSONNE_VIA_COCO:
        det[CLASSE_PERSONNE] = []
        for box in model_personne(frame, classes=[0], conf=SEUILS[CLASSE_PERSONNE],
                                  imgsz=TAILLE_DETECTION_PERSONNE, verbose=False)[0].boxes:
            det[CLASSE_PERSONNE].append((tuple(map(int, box.xyxy[0])), float(box.conf[0])))

    # Gilet : option de vérification par la couleur (un faux gilet devient « no-vest »)
    gilets_ok, gilets_refuses = [], []
    for coords, conf in det[CLASSE_GILET]:
        part = part_couleur_gilet(frame, coords) if VERIFIER_COULEUR_GILET else 1.0
        (gilets_ok if part >= PART_COULEUR_MIN or not VERIFIER_COULEUR_GILET else gilets_refuses).append((coords, conf, part))

    sans_casque = retirer_conflits(det[CLASSE_CASQUE], det[CLASSE_SANS_CASQUE])
    sans_gilet = retirer_conflits([(c, f) for c, f, _ in gilets_ok],
                                  det[CLASSE_SANS_GILET] + [(c, f) for c, f, _ in gilets_refuses])

    dessins = []
    for coords, conf in det[CLASSE_CASQUE]:
        dessins.append((*coords, BLEU_CLAIR, 2, f"casque {conf:.2f}", 0.55))
    for coords, conf, part in gilets_ok:
        texte = f"gilet {conf:.2f}" if not VERIFIER_COULEUR_GILET else f"gilet (couleur {part:.0%}) {conf:.2f}"
        dessins.append((*coords, JAUNE, 2, texte, 0.55))
    for coords, conf in sans_casque:
        dessins.append((*coords, ROUGE, 3, f"SANS CASQUE {conf:.2f}", 0.6))
    for coords, conf in sans_gilet:
        dessins.append((*coords, ROUGE, 3, f"SANS GILET {conf:.2f}", 0.6))

    # Les personnes : cadre rouge si une infraction se trouve dans leur boîte, gris sinon
    zone_px = zone_en_pixels(frame.shape)
    intrusion = False
    for coords, conf in det[CLASSE_PERSONNE]:
        manquants = []
        if any(centre_dans(c, coords) for c, _ in sans_casque):
            manquants.append(LIBELLES[CLASSE_SANS_CASQUE])
        if any(centre_dans(c, coords) for c, _ in sans_gilet):
            manquants.append(LIBELLES[CLASSE_SANS_GILET])
        if zone_px is not None and personne_dans_zone(coords, zone_px):
            manquants.append(LIBELLE_ZONE)
            intrusion = True
        if manquants:
            dessins.append((*coords, ROUGE, 3, "DANGER : " + ", ".join(manquants), 0.7))
        else:
            dessins.append((*coords, GRIS, 1, "", 0.5))

    infractions = set()
    if sans_casque:
        infractions.add(LIBELLES[CLASSE_SANS_CASQUE])
    if sans_gilet:
        infractions.add(LIBELLES[CLASSE_SANS_GILET])
    if intrusion:
        infractions.add(LIBELLE_ZONE)
    return dessins, infractions


def boucle_detection():
    debut_infraction = None
    derniere_infraction = 0.0
    derniere_alerte = 0.0
    fin_banniere = 0.0
    dernier_id = -1

    while True:
        with verrou:
            frame, frame_id = etat["frame"], etat["frame_id"]
        if frame is None or frame_id == dernier_id:
            time.sleep(0.005)
            continue
        dernier_id = frame_id
        frame = frame.copy()

        dessins, infractions = analyser(frame)
        maintenant = time.time()

        nouvelle_alerte = None
        if infractions:
            derniere_infraction = maintenant
            if debut_infraction is None:
                debut_infraction = maintenant
            if (maintenant - debut_infraction >= DELAI_ALERTE
                    and maintenant - derniere_alerte >= PAUSE_ENTRE_ALERTES):
                derniere_alerte = maintenant
                fin_banniere = maintenant + DUREE_BANNIERE
                nouvelle_alerte = sorted(infractions)
        elif debut_infraction is not None and maintenant - derniere_infraction > TOLERANCE:
            debut_infraction = None

        photo = None
        if nouvelle_alerte:
            photo = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            dessiner_zone(frame, zone_en_pixels(frame.shape))
            dessiner(frame, dessins)
            cv2.imwrite(os.path.join(DOSSIER_PHOTOS, photo), frame)

        with verrou:
            etat["dessins"] = dessins
            etat["dessins_heure"] = maintenant
            etat["alerte"] = maintenant < fin_banniere
            if nouvelle_alerte:
                etat["nb_alertes"] += 1
                etat["alerte_id"] += 1
                etat["historique"].insert(0, {
                    "heure": datetime.now().strftime("%H:%M:%S"),
                    "classes": ", ".join(nouvelle_alerte),
                    "photo": photo,
                })
                del etat["historique"][10:]


def flux_video():
    dernier = -1
    while True:
        with verrou:
            jpeg, jpeg_id = etat["jpeg"], etat["jpeg_id"]
        if jpeg is None or jpeg_id == dernier:
            time.sleep(0.005)
            continue
        dernier = jpeg_id
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")


@app.route("/")
def accueil():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(flux_video(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    with verrou:
        return jsonify({
            "alerte": etat["alerte"],
            "alerte_id": etat["alerte_id"],
            "nb_alertes": etat["nb_alertes"],
            "historique": etat["historique"],
        })


@app.route("/photos/<nom>")
def photos(nom):
    return send_from_directory(DOSSIER_PHOTOS, nom)


@app.route("/zone", methods=["GET"])
def lire_zone():
    with verrou:
        return jsonify({"points": etat["zone"]})


@app.route("/zone", methods=["POST"])
def definir_zone():
    """Reçoit {"points": [[x, y], ...]} en coordonnées relatives. Liste vide = effacer."""
    donnees = request.get_json(silent=True) or {}
    try:
        points = [[min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)]
                  for x, y in donnees.get("points", [])]
    except (TypeError, ValueError):
        return jsonify({"erreur": "points invalides"}), 400
    if 0 < len(points) < 3:
        return jsonify({"erreur": "il faut au moins 3 points"}), 400
    with verrou:
        etat["zone"] = points
    return jsonify({"ok": True, "nb_points": len(points)})


if __name__ == "__main__":
    threading.Thread(target=boucle_camera, daemon=True).start()
    threading.Thread(target=boucle_detection, daemon=True).start()
    print("Ouvrez http://localhost:5000 (ou http://<IP_de_l_ordinateur>:5000 sur le réseau)")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)