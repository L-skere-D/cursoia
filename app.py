from flask import Flask, request, jsonify
from flask_cors import CORS
import unicodedata
import re
import json
import os
import random
import joblib

app = Flask(__name__)
CORS(app)

modelo = joblib.load("modelo.pkl")

DB_FILE = "db.json"

# =========================
# DB
# =========================

def cargar_db():
    if not os.path.exists(DB_FILE):
        return {"citas": [], "usuarios": {}}
    with open(DB_FILE, "r") as f:
        return json.load(f)

def guardar_db(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f, indent=2)

# =========================
# NLP
# =========================

def limpiar_texto(texto):
    texto = texto.lower()
    texto = unicodedata.normalize('NFKD', texto).encode('ascii','ignore').decode('utf-8')
    texto = re.sub(r'[^a-zA-Z0-9\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def es_texto_valido(texto):
    if len(texto) < 3:
        return False

    palabras_clave = [
        "dolor","fiebre","mareo","nausea","cabeza",
        "pecho","corazon","piel","diente","estomago"
    ]

    return any(p in texto for p in palabras_clave)

def detectar_por_reglas(texto):
    if any(p in texto for p in ["piel","picazon","erupcion"]):
        return "dermatologo"
    if any(p in texto for p in ["pecho","corazon"]):
        return "cardiologo"
    if any(p in texto for p in ["cabeza","mareo"]):
        return "neurologo"
    if any(p in texto for p in ["diente","muela"]):
        return "odontologo"
    if any(p in texto for p in ["estomago","gastritis","nausea","acidez"]):
        return "gastroenterologo"
    return None

def detectar_urgencia(texto):
    if any(p in texto for p in [
        "no puedo respirar","dolor fuerte pecho","presion en el pecho","desmayo"
    ]):
        return "alta"
    if any(p in texto for p in ["dolor","fiebre","mareo"]):
        return "media"
    return "baja"

def predecir(texto):
    try:
        pred = modelo.predict([texto])[0]
        prob = max(modelo.predict_proba([texto])[0])
        return pred, prob
    except:
        return "medico_general", 0.0

def respuesta_no_entendida():
    return random.choice([
        "🤔 No entendí bien tu síntoma. ¿Puedes explicarlo mejor?",
        "👨‍⚕️ Dame más detalles para ayudarte mejor.",
        "🤖 No me quedó claro. ¿Qué te duele exactamente?"
    ])

def generar_respuesta(especialista, urgencia, confianza):
    urg = {
        "alta": "🔴 Alta (atención inmediata)",
        "media": "🟡 Media",
        "baja": "🟢 Baja"
    }

    return (
        f"👨‍⚕️ Especialista: {especialista}\n\n"
        f"🚨 Urgencia: {urg[urgencia]}\n\n"
        f"📊 Confianza: {round(confianza*100)}%\n\n"
        f"📅 Te muestro doctores disponibles 👇"
    )

# =========================
# DATA
# =========================

doctores_db = {
    "neurologo": ["Dr. Pérez","Dra. Gómez"],
    "dermatologo": ["Dr. Ruiz","Dra. Torres"],
    "cardiologo": ["Dr. Sánchez"],
    "odontologo": ["Dr. Castillo"],
    "gastroenterologo": ["Dr. López"],
    "medico_general": ["Dr. General"]
}

agenda_db = {
    "Dr. Pérez": ["09:00","10:00"],
    "Dra. Gómez": ["14:00"],
    "Dr. Ruiz": ["11:00"],
    "Dra. Torres": ["15:00"],
    "Dr. Sánchez": ["13:00"],
    "Dr. Castillo": ["16:00"],
    "Dr. López": ["12:00"],
    "Dr. General": ["08:00"]
}

# =========================
# CORE
# =========================

def analizar_completo(texto):
    texto = limpiar_texto(texto)

    pred, conf = predecir(texto)
    regla = detectar_por_reglas(texto)
    especialista = regla if regla else pred

    if not es_texto_valido(texto) or conf < 0.20:
        return {
            "mensaje": respuesta_no_entendida(),
            "especialista": None,
            "urgencia": None,
            "confianza": float(round(conf, 2)),
            "doctores": []
        }

    urgencia = detectar_urgencia(texto)
    mensaje = generar_respuesta(especialista, urgencia, conf)

    return {
        "mensaje": mensaje,
        "especialista": especialista,
        "urgencia": urgencia,
        "confianza": float(round(conf, 2)),
        "doctores": doctores_db.get(especialista, [])
    }

# =========================
# ROUTES
# =========================

@app.route("/analizar", methods=["POST"])
def analizar():
    data = request.json
    return jsonify(analizar_completo(data.get("texto", "")))

@app.route("/horarios", methods=["POST"])
def horarios():
    doc = request.json.get("doctor")
    return jsonify({"horarios": agenda_db.get(doc, [])})

@app.route("/reservar", methods=["POST"])
def reservar():
    db = cargar_db()
    db["citas"].append(request.json)
    guardar_db(db)
    return jsonify({"mensaje": "Cita guardada"})

@app.route("/citas", methods=["GET"])
def citas():
    return jsonify(cargar_db())

# 🔥 FIX DEL ERROR 404
@app.route("/grafico_dinamico", methods=["POST"])
def grafico():
    return jsonify({"imagen": ""})

# =========================
# RUN
# =========================

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)