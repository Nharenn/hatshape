"""
HATSHAPE AI - API Backend (FastAPI)
Ejecuta: uvicorn hatshape_api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
  POST /api/measure   → Recibe imagen base64, retorna mediciones
  GET  /api/sizes     → Tabla de tallas
  GET  /api/shapes    → Formas y recomendaciones
  GET  /              → Sirve el frontend (index.html)
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cv2
import numpy as np
import math
import base64
import os
import sys
import urllib.request

# -------------------------------------------------------
# DESCARGAR MODELO
# -------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"

def descargar_modelo():
    if os.path.exists(MODEL_PATH):
        return
    print("Descargando modelo FaceLandmarker...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"  OK -> {MODEL_PATH}")

descargar_modelo()

# -------------------------------------------------------
# MEDIAPIPE
# -------------------------------------------------------

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

INTERCANTAL_CM = 3.0

LM = {
    "forehead_top": 10, "chin": 152,
    "left_temple": 234, "right_temple": 454,
    "left_forehead": 71, "right_forehead": 301,
    "left_cheekbone": 93, "right_cheekbone": 323,
    "left_jaw": 172, "right_jaw": 397,
    "left_eye_inner": 133, "right_eye_inner": 362,
    "nose_bridge": 6, "left_ear": 234, "right_ear": 454,
}

TALLAS = {
    "XXS": (44.0, 51.0), "XS": (51.1, 52.0), "S": (52.1, 54.0), "M": (54.1, 56.0),
    "L": (56.1, 58.0), "XL": (58.1, 60.0), "XXL": (60.1, 64.0),
}

RECOMENDACIONES = {
    "Redonda": {
        "sombreros": ["Fedora", "Llanero", "Copa alta", "Panama"],
        "evitar": ["Gorras redondas", "Boinas ajustadas"],
        "tip": "Copa alta y ala media alargan el rostro."
    },
    "Ovalada": {
        "sombreros": ["Cualquier estilo", "Fedora", "Boina", "Panama"],
        "evitar": ["Sombreros muy grandes"],
        "tip": "Forma versatil, casi todo queda bien."
    },
    "Cuadrada": {
        "sombreros": ["Llanero", "Cowboy", "Fedora ala ancha", "Bucket hat"],
        "evitar": ["Copa cuadrada", "Gorras ajustadas"],
        "tip": "Alas curvadas suavizan los angulos."
    },
    "Alargada": {
        "sombreros": ["Boina", "Newsboy", "Ala ancha", "Bucket hat"],
        "evitar": ["Copa alta", "Top hat"],
        "tip": "Copa baja y ala ancha equilibran."
    },
    "Corazon": {
        "sombreros": ["Fedora ala media", "Cloche", "Boina", "Newsboy"],
        "evitar": ["Copa muy ancha arriba"],
        "tip": "Sombreros anchos abajo equilibran la frente."
    },
    "Diamante": {
        "sombreros": ["Fedora", "Newsboy", "Ala media", "Bucket hat"],
        "evitar": ["Gorras ajustadas en sienes"],
        "tip": "Volumen arriba y abajo complementan."
    },
    "Rectangular": {
        "sombreros": ["Llanero", "Cowboy", "Fedora ala ancha", "Boina grande"],
        "evitar": ["Copa muy alta y recta"],
        "tip": "Alas anchas y curvas suavizan la forma."
    },
}

# Crear detector global
def crear_detector():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)

detector = crear_detector()

# -------------------------------------------------------
# FUNCIONES DE MEDICIÓN
# -------------------------------------------------------

def pt(fl, idx, w, h):
    p = fl[idx]
    return (p.x * w, p.y * h)

def di(p1, p2):
    return math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)

def medir_imagen(image_bgr):
    """Recibe imagen BGR, retorna dict de mediciones o None."""
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if not result.face_landmarks:
        return None

    fl = result.face_landmarks[0]

    # Escala
    dd = di(pt(fl, LM["left_eye_inner"], w, h), pt(fl, LM["right_eye_inner"], w, h))
    esc = INTERCANTAL_CM / dd if dd > 1 else 0
    if esc <= 0:
        return None

    # Mediciones
    m_ancho = di(pt(fl, LM["left_temple"], w, h), pt(fl, LM["right_temple"], w, h)) * esc
    m_frente = di(pt(fl, LM["left_forehead"], w, h), pt(fl, LM["right_forehead"], w, h)) * esc
    m_pomulos = di(pt(fl, LM["left_cheekbone"], w, h), pt(fl, LM["right_cheekbone"], w, h)) * esc
    m_mandibula = di(pt(fl, LM["left_jaw"], w, h), pt(fl, LM["right_jaw"], w, h)) * esc
    m_largo = di(pt(fl, LM["forehead_top"], w, h), pt(fl, LM["chin"], w, h)) * esc

    # Ancho corregido: el cráneo es ~10% más ancho que los landmarks visibles de la cara
    m_ancho = m_ancho * 1.10

    # Profundidad: proporción antropométrica real (cráneo ~130% del ancho temple-to-temple)
    # Más fiable que coordenadas Z de cámara frontal de un solo plano
    m_prof = m_ancho * 1.30

    # Circunferencia
    a, b = m_ancho / 2, m_prof / 2
    hh = ((a - b)**2) / ((a + b)**2) if (a + b) > 0 else 0
    m_circ = math.pi * (a + b) * (1 + (3*hh) / (10 + math.sqrt(4 - 3*hh))) if (a > 0 and b > 0) else 0

    m_ic = (m_ancho / m_prof * 100) if m_prof > 0 else 0

    # Forma
    def clasificar(frente, pomulos, mandibula, largo):
        if pomulos == 0 or frente == 0:
            return "Ovalada"
        rl = largo / pomulos
        rf = frente / mandibula if mandibula > 0 else 1.0
        rp = pomulos / frente
        if rl < 1.1:
            if abs(rf - 1.0) < 0.15: return "Redonda"
            elif rf > 1.15: return "Corazon"
            else: return "Cuadrada"
        elif rl < 1.3:
            if rp > 1.1 and rf > 1.1: return "Diamante"
            elif abs(rf - 1.0) < 0.1 and abs(rp - 1.0) < 0.1: return "Cuadrada"
            elif rf > 1.2: return "Corazon"
            else: return "Ovalada"
        else:
            if abs(rf - 1.0) < 0.15: return "Alargada"
            elif rf > 1.15: return "Corazon"
            else: return "Rectangular"

    m_forma = clasificar(m_frente, m_pomulos, m_mandibula, m_largo)

    # Talla
    m_talla = "XS"
    for t, (mn, mx) in TALLAS.items():
        if mn <= m_circ <= mx:
            m_talla = t
            break
    else:
        m_talla = "XXL" if m_circ > 64 else "XS"

    # Landmarks para dibujar en el frontend
    landmarks_out = []
    key_indices = [
        LM["forehead_top"], LM["chin"],
        LM["left_temple"], LM["right_temple"],
        LM["left_forehead"], LM["right_forehead"],
        LM["left_cheekbone"], LM["right_cheekbone"],
        LM["left_jaw"], LM["right_jaw"],
        LM["left_eye_inner"], LM["right_eye_inner"],
    ]
    for idx in key_indices:
        p = fl[idx]
        landmarks_out.append({"x": round(p.x, 4), "y": round(p.y, 4)})

    rec = RECOMENDACIONES.get(m_forma, {})

    return {
        "ancho": round(m_ancho, 1),
        "frente": round(m_frente, 1),
        "pomulos": round(m_pomulos, 1),
        "mandibula": round(m_mandibula, 1),
        "largo": round(m_largo, 1),
        "profundidad": round(m_prof, 1),
        "circunferencia": round(m_circ, 1),
        "indice_cefalico": round(m_ic, 1),
        "forma": m_forma,
        "talla": m_talla,
        "recomendados": rec.get("sombreros", []),
        "evitar": rec.get("evitar", []),
        "tip": rec.get("tip", ""),
        "landmarks": landmarks_out,
    }


# -------------------------------------------------------
# FASTAPI APP
# -------------------------------------------------------

app = FastAPI(title="HATSHAPE AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ImageRequest(BaseModel):
    image: str  # base64 encoded JPEG/PNG

@app.post("/api/measure")
async def measure(req: ImageRequest):
    """Recibe imagen base64, retorna mediciones."""
    try:
        # Decodificar base64
        img_data = req.image
        if "," in img_data:
            img_data = img_data.split(",")[1]

        img_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

        result = medir_imagen(image)
        if result is None:
            return JSONResponse(
                status_code=200,
                content={"success": False, "error": "No se detectó rostro", "data": None}
            )

        return {"success": True, "data": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sizes")
async def get_sizes():
    """Retorna tabla de tallas."""
    sizes = []
    for t, (mn, mx) in TALLAS.items():
        sizes.append({"talla": t, "min_cm": mn, "max_cm": mx})
    return {"sizes": sizes}

@app.get("/api/shapes")
async def get_shapes():
    """Retorna formas y recomendaciones."""
    return {"shapes": RECOMENDACIONES}

# Servir frontend
@app.get("/")
async def root():
    return FileResponse(os.path.join(BASE_DIR, "hatshape_index.html"))

@app.get("/{path:path}")
async def static_files(path: str):
    full_path = os.path.join(BASE_DIR, path)
    if os.path.exists(full_path):
        return FileResponse(full_path)
    raise HTTPException(status_code=404)
