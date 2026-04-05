"""
database/db.py
SQLite database for PolyGen — stores detected fake images and generated media metadata.
Physical files go to:
  - database/detection_storage/  (fake detections)
  - database/generation_storage/ (generated images/videos)
"""

import sqlite3
import os
import shutil
import base64
from datetime import datetime

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "polygen.db")
DETECTION_STORAGE = os.path.join(BASE_DIR, "detection_storage")
GENERATION_STORAGE = os.path.join(BASE_DIR, "generation_storage")

# Ensure folders exist
os.makedirs(DETECTION_STORAGE, exist_ok=True)
os.makedirs(GENERATION_STORAGE, exist_ok=True)


# ── DB Init ──────────────────────────────────────────────────────────────────
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS fake_detections (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            filename      TEXT NOT NULL,
            file_path     TEXT NOT NULL,
            fake_prob     REAL NOT NULL,
            confidence    REAL NOT NULL,
            media_type    TEXT NOT NULL DEFAULT 'image',
            timestamp     TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS generated_media (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            filename      TEXT NOT NULL,
            file_path     TEXT NOT NULL,
            prompt        TEXT DEFAULT '',
            media_type    TEXT NOT NULL DEFAULT 'image',
            timestamp     TEXT NOT NULL,
            generation_time REAL DEFAULT 0.0
        );

        CREATE TABLE IF NOT EXISTS user_feedback (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            filename        TEXT NOT NULL,
            file_path       TEXT NOT NULL,
            predicted_label TEXT NOT NULL,
            true_label      TEXT NOT NULL,
            fake_prob       REAL NOT NULL,
            confidence      REAL NOT NULL,
            was_correct     INTEGER NOT NULL DEFAULT 1,
            media_type      TEXT NOT NULL DEFAULT 'image',
            timestamp       TEXT NOT NULL
        );
    """)
    conn.commit()
    
    # Try to add the column if the table already exists from an older version
    try:
        cur.execute("ALTER TABLE generated_media ADD COLUMN generation_time REAL DEFAULT 0.0;")
        conn.commit()
    except sqlite3.OperationalError:
        pass # Column likely already exists
        
    conn.close()


# ── Detection Storage ─────────────────────────────────────────────────────────
def save_detection(image_bytes: bytes, fake_prob: float, confidence: float,
                   media_type: str = "image", ext: str = ".jpg") -> dict:
    """
    Save a detected fake image/frame to detection_storage and record metadata.
    Returns the new DB row as a dict.
    """
    ts = datetime.now()
    filename = f"fake_{ts.strftime('%Y%m%d_%H%M%S_%f')}{ext}"
    file_path = os.path.join(DETECTION_STORAGE, filename)

    with open(file_path, "wb") as f:
        f.write(image_bytes)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO fake_detections (filename, file_path, fake_prob, confidence, media_type, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (filename, file_path, fake_prob, confidence, media_type, ts.isoformat())
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()

    return {
        "id": row_id,
        "filename": filename,
        "file_path": file_path,
        "fake_prob": fake_prob,
        "confidence": confidence,
        "media_type": media_type,
        "timestamp": ts.isoformat()
    }


def get_all_detections() -> list:
    """Return all fake detection records, newest first, with base64 image data."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM fake_detections ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()

    results = []
    for row in rows:
        rec = dict(row)
        # Embed base64 for easy frontend display
        try:
            with open(rec["file_path"], "rb") as f:
                rec["image_b64"] = base64.b64encode(f.read()).decode("utf-8")
        except Exception:
            rec["image_b64"] = ""
        results.append(rec)
    return results


def get_detection_count() -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as total FROM fake_detections")
    total = cur.fetchone()["total"]
    cur.execute("SELECT COUNT(*) as img FROM fake_detections WHERE media_type='image'")
    images = cur.fetchone()["img"]
    cur.execute("SELECT COUNT(*) as vid FROM fake_detections WHERE media_type='video'")
    videos = cur.fetchone()["vid"]
    conn.close()
    return {"total": total, "images": images, "videos": videos}


# ── Generation Storage ────────────────────────────────────────────────────────
def save_generated(image_bytes: bytes, prompt: str = "",
                   media_type: str = "image", ext: str = ".png", generation_time: float = 0.0) -> dict:
    """
    Save a generated image/video to generation_storage and record metadata.
    """
    ts = datetime.now()
    filename = f"gen_{ts.strftime('%Y%m%d_%H%M%S_%f')}{ext}"
    file_path = os.path.join(GENERATION_STORAGE, filename)

    with open(file_path, "wb") as f:
        f.write(image_bytes)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO generated_media (filename, file_path, prompt, media_type, timestamp, generation_time) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (filename, file_path, prompt[:500], media_type, ts.isoformat(), generation_time)
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()

    return {
        "id": row_id,
        "filename": filename,
        "file_path": file_path,
        "prompt": prompt,
        "media_type": media_type,
        "timestamp": ts.isoformat(),
        "generation_time": generation_time
    }


def get_all_generated() -> list:
    """Return all generated media records, newest first, with base64 data for images."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM generated_media ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()

    results = []
    for row in rows:
        rec = dict(row)
        if rec["media_type"] == "image":
            try:
                with open(rec["file_path"], "rb") as f:
                    rec["image_b64"] = base64.b64encode(f.read()).decode("utf-8")
            except Exception:
                rec["image_b64"] = ""
        else:
            rec["image_b64"] = ""
        results.append(rec)
    return results


def get_generation_count() -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as total FROM generated_media")
    total = cur.fetchone()["total"]
    cur.execute("SELECT COUNT(*) as img FROM generated_media WHERE media_type='image'")
    images = cur.fetchone()["img"]
    cur.execute("SELECT COUNT(*) as vid FROM generated_media WHERE media_type='video'")
    videos = cur.fetchone()["vid"]
    conn.close()
    return {"total": total, "images": images, "videos": videos}


# ── User Feedback Storage ─────────────────────────────────────────────────────
FEEDBACK_STORAGE = os.path.join(BASE_DIR, "feedback_storage")
os.makedirs(FEEDBACK_STORAGE, exist_ok=True)


def save_feedback(image_bytes: bytes, predicted_label: str, true_label: str,
                  fake_prob: float, confidence: float,
                  media_type: str = "image", ext: str = ".jpg") -> dict:
    """
    Save user feedback on a detection prediction.
    Stores the image for potential future fine-tuning.
    """
    ts = datetime.now()
    was_correct = 1 if predicted_label == true_label else 0
    filename = f"fb_{true_label.lower()}_{ts.strftime('%Y%m%d_%H%M%S_%f')}{ext}"
    file_path = os.path.join(FEEDBACK_STORAGE, filename)

    with open(file_path, "wb") as f:
        f.write(image_bytes)

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO user_feedback "
        "(filename, file_path, predicted_label, true_label, fake_prob, confidence, was_correct, media_type, timestamp) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (filename, file_path, predicted_label, true_label, fake_prob, confidence, was_correct, media_type, ts.isoformat())
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()

    return {
        "id": row_id,
        "filename": filename,
        "predicted_label": predicted_label,
        "true_label": true_label,
        "was_correct": was_correct,
        "timestamp": ts.isoformat()
    }


def get_feedback_stats() -> dict:
    """Return feedback accuracy statistics."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as total FROM user_feedback")
    total = cur.fetchone()["total"]
    cur.execute("SELECT COUNT(*) as correct FROM user_feedback WHERE was_correct = 1")
    correct = cur.fetchone()["correct"]
    cur.execute("SELECT COUNT(*) as incorrect FROM user_feedback WHERE was_correct = 0")
    incorrect = cur.fetchone()["incorrect"]
    conn.close()

    accuracy = (correct / total * 100) if total > 0 else 0.0
    return {
        "total_feedback": total,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(accuracy, 2)
    }


# Initialise immediately on import
init_db()
