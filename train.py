import pandas as pd
import numpy as np
import joblib
import unicodedata
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

# =========================
# LIMPIEZA
# =========================
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize('NFKD', texto).encode('ascii','ignore').decode('utf-8')
    texto = re.sub(r'[^a-zA-Z0-9\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# =========================
# DATASET
# =========================
df = pd.read_csv("dataset.csv")
df.columns = df.columns.str.lower()

df["sintoma"] = df["sintoma"].apply(limpiar_texto)

X = df["sintoma"]
y = df["especialista"]

# =========================
# PIPELINE PRO
# =========================
vectorizer = TfidfVectorizer(
    ngram_range=(1,3),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True
)

base_model = LinearSVC()

modelo = Pipeline([
    ("tfidf", vectorizer),
    ("clf", CalibratedClassifierCV(base_model))
])

# =========================
# ENTRENAMIENTO
# =========================
print("🔄 Entrenando modelo PRO...")
modelo.fit(X, y)

joblib.dump(modelo, "modelo.pkl")
print("💾 Modelo guardado")

# =========================
# PREDICCIÓN REAL
# =========================
def predecir(texto):
    texto = limpiar_texto(texto)

    probs = modelo.predict_proba([texto])[0]
    clases = modelo.classes_

    resultados = sorted(zip(clases, probs), key=lambda x: x[1], reverse=True)

    return [(c, float(p)*100) for c, p in resultados[:3]]

# =========================
# TRIAGE REAL
# =========================
def triage(texto):
    urgencia_keywords = {
        "alta": ["no puedo respirar", "dolor pecho fuerte", "desmayo"],
        "media": ["dolor", "fiebre", "mareo"],
    }

    texto = texto.lower()

    if any(k in texto for k in urgencia_keywords["alta"]):
        return "🔴 EMERGENCIA"
    if any(k in texto for k in urgencia_keywords["media"]):
        return "🟡 PRIORIDAD MEDIA"

    return "🟢 NORMAL"

# =========================
# GRAFICAR
# =========================
def graficar(texto, resultados):
    labels = [r[0] for r in resultados]
    values = [r[1] for r in resultados]

    plt.figure(figsize=(6,4))
    plt.bar(labels, values)
    plt.title(f"Predicción: {texto}")
    plt.ylabel("Confianza %")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()

# =========================
# TEST PRO
# =========================
tests = [
    "me duele la cabeza cuando estudio",
    "tengo dolor fuerte en el pecho al correr",
    "me pica la piel con manchas rojas",
    "dolor de estomago despues de comer",
    "me duele la rodilla al caminar",
    "me duele los dientes al comer ",
    "moderado ardor estomacal"
]

print("\n🧠 SISTEMA MÉDICO PRO\n")

for t in tests:
    print("\n🔎", t)

    pred = predecir(t)
    print("📊", pred)

    print("🚨 TRIAGE:", triage(t))

    graficar(t, pred)