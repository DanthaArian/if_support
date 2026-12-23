"""Tool functions used by the IF-Support AI hybrid agent."""
import csv
import hashlib
import re
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "if_support_model.joblib"
DATASET_PATH = BASE_DIR / "dataset_if_support_update.xlsx"
TICKETS_PATH = BASE_DIR / "tickets.csv"
CATEGORIES = ["Akademik & Kurikulum", "Fasilitas & Sarana Prasarana", "Laboratorium & Praktikum", "Organisasi & Kemahasiswaan"]
UNITS = {CATEGORIES[0]: "Unit Akademik / Prodi", CATEGORIES[1]: "Unit Sarana & Prasarana", CATEGORIES[2]: "Laboran / Koordinator Praktikum", CATEGORIES[3]: "Bagian Kemahasiswaan"}
FIELDS = ["ticket_id", "timestamp", "query", "category", "confidence", "priority", "entities", "unit_tujuan", "status"]

def ticket_fingerprint(query: str, category: str, entities: str) -> str:
    """Build a stable fingerprint used to prevent duplicate active tickets."""
    value = f"{clean_text(query)}|{clean_text(category)}|{clean_text(entities)}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def clean_text(text: str) -> str:
    """Normalize text consistently with the training preprocessing pipeline."""
    text = str(text).lower()
    text = re.sub(r"@[\w.-]+|https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\(\s*seri\s+[a-z0-9]+\s*\)", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()

def extract_entities(text: str) -> str:
    """Extract useful campus entities such as NIMs, room numbers, labs, and locations."""
    found = []
    for label, pattern in [("NIM", r"\b\d{8,12}\b"), ("ruangan", r"\b(?:ruang|r\.)\s*[a-z]?\s*\d+[a-z]?\b"), ("lab/lokasi", r"\b(?:lab(?:oratorium)?|gedung|kampus|ruang)\s+[a-z0-9-]+(?:\s+[a-z0-9-]+)?")]:
        for value in re.findall(pattern, str(text), re.I): found.append(f"{label}: {value}")
    locations = r"\b(?:lt\.?\s*\d+|lantai\s+\d+|saintek|fst|ruang\s+\d+(?:\.\d+)?|kamar\s+mandi|toilet|wc|lorong|koridor|kelas|ruang|gedung|lab(?:oratorium)?|mushola|parkiran|taman|kantin)\b"
    for value in re.findall(locations, str(text), re.I): found.append(f"lokasi: {value.lower()}")
    return "; ".join(dict.fromkeys(found)) or "Tidak terdeteksi"

def determine_priority(text: str) -> str:
    """Return Tinggi for urgent safety/access words, otherwise Normal."""
    return "Tinggi" if re.search(r"(darurat|meledak|terbakar|konslet|korslet|asap|percikan|pecah|roboh|banjir|bahaya|kebakaran|tidak bisa akses|segera|urgent|rusak|mati|mati total|error|bocor|patah|hilang|parah|hancur|ambruk|jebol|retak|runtuh|mampet)", str(text), re.I) else "Normal"

def classify_complaint(text: str) -> dict:
    """Classify a student query with the local TF-IDF + Logistic Regression model."""
    model = joblib.load(MODEL_PATH)
    probs = model.predict_proba([clean_text(text)])[0]
    labels = list(model.classes_)
    distribution = {label: round(float(prob), 6) for label, prob in zip(labels, probs)}
    category = labels[int(probs.argmax())]
    return {"category": category, "confidence": round(float(probs.max()), 6), "confidence_percent": round(float(probs.max() * 100), 2), "probabilities": distribution, "entities": extract_entities(text), "priority": determine_priority(text), "unit_tujuan": UNITS.get(category, "Layanan terkait")}

def create_ticket(query: str, category: str, confidence: float, priority: str, entities: str) -> dict:
    """Create the next sequential IF ticket and persist it to tickets.csv."""
    rows = []
    if TICKETS_PATH.exists(): rows = list(csv.DictReader(TICKETS_PATH.open(encoding="utf-8", newline="")))
    fingerprint = ticket_fingerprint(query, category, entities)
    for old in rows:
        if old.get("status", "Open") != "Resolved" and ticket_fingerprint(old.get("query", ""), old.get("category", ""), old.get("entities", "")) == fingerprint:
            return {**old, "duplicate": True, "message": "Keluhan serupa sudah tercatat."}
    year = datetime.now().year
    numbers = [int(r["ticket_id"].split("-")[-1]) for r in rows if r.get("ticket_id", "").startswith(f"IF-{year}-") and r["ticket_id"].split("-")[-1].isdigit()]
    ticket_id = f"IF-{year}-{(max(numbers, default=0) + 1):03d}"
    record = {"ticket_id": ticket_id, "timestamp": datetime.now().isoformat(timespec="seconds"), "query": query, "category": category, "confidence": round(float(confidence), 4), "priority": priority, "entities": entities, "unit_tujuan": UNITS.get(category, "Layanan terkait"), "status": "Open"}
    with TICKETS_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS); writer.writeheader(); writer.writerows(rows + [record])
    return {**record, "duplicate": False}

def check_ticket_status(ticket_id: str) -> dict:
    """Look up a ticket ID and return its current status and details."""
    if not TICKETS_PATH.exists(): return {"found": False, "message": "Belum ada tiket tersimpan."}
    for row in csv.DictReader(TICKETS_PATH.open(encoding="utf-8", newline="")):
        if row.get("ticket_id", "").upper() == ticket_id.strip().upper(): return {"found": True, **row}
    return {"found": False, "message": f"Tiket {ticket_id} tidak ditemukan."}

def search_similar_cases(query: str, top_k: int = 3) -> list:
    """Retrieve the most similar historical dataset examples using TF-IDF cosine similarity."""
    df = pd.read_excel(DATASET_PATH, sheet_name="Dataset")
    texts = df["text"].fillna("").astype(str).map(clean_text).tolist()
    matrix = TfidfVectorizer().fit_transform(texts + [clean_text(query)])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    result = df.iloc[scores.argsort()[-top_k:][::-1]].copy()
    result["similarity"] = scores[result.index].round(4)
    return result[[c for c in ["text", "category", "similarity"] if c in result]].to_dict(orient="records")
