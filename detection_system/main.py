import json
import os
import re
from datetime import datetime
from pathlib import Path
from time import monotonic

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / "Ultralytics"))

import cv2
import pytesseract
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
DB_CONFIG_PATH = BASE_DIR / "db_config.json"
UPLOAD_DIR = BASE_DIR / "uploads"
SNAPSHOT_DIR = BASE_DIR / "violations"

WITHOUT_HELMET_CLASS = 1
PLATE_CLASS = 3
CONFIDENCE_THRESHOLD = 0.45
SAVE_COOLDOWN_SECONDS = 8

DEFAULT_DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "root",
    "password": "",
    "database": "helmet_detection_system",
    "tesseract_path": r"C:/Program Files/Tesseract-OCR/tesseract.exe",
}

UPLOAD_DIR.mkdir(exist_ok=True)
SNAPSHOT_DIR.mkdir(exist_ok=True)

model = YOLO(str(MODEL_PATH))
_last_saved = {}


def _get_mysql_module():
    try:
        import mysql.connector  # type: ignore

        return mysql.connector
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "MySQL driver is missing. Install 'mysql-connector-python' in the Detection environment."
        ) from exc


def load_db_config():
    if not DB_CONFIG_PATH.exists():
        DB_CONFIG_PATH.write_text(json.dumps(DEFAULT_DB_CONFIG, indent=2), encoding="utf-8")
        raise RuntimeError(
            f"Database config file created at {DB_CONFIG_PATH}. Fill in your MySQL settings and restart the app."
        )

    with DB_CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_keys = {"host", "port", "user", "password", "database", "tesseract_path"}
    missing = sorted(required_keys - set(config))
    if missing:
        raise RuntimeError(f"db_config.json is missing keys: {', '.join(missing)}")

    database_name = str(config["database"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9_]+", database_name):
        raise RuntimeError("Database name in db_config.json must contain only letters, numbers, and underscores.")

    config["database"] = database_name
    config["port"] = int(config["port"])
    config["tesseract_path"] = str(config["tesseract_path"]).strip()
    if not config["tesseract_path"]:
        raise RuntimeError("tesseract_path in db_config.json cannot be empty.")
    return config


def configure_tesseract():
    config = load_db_config()
    tesseract_path = Path(config["tesseract_path"])
    if not tesseract_path.exists():
        raise RuntimeError(f"Tesseract executable not found at: {tesseract_path}")
    pytesseract.pytesseract.tesseract_cmd = str(tesseract_path)


def _connect(include_database=True):
    mysql_connector = _get_mysql_module()
    config = load_db_config()

    connection_args = {
        "host": config["host"],
        "port": config["port"],
        "user": config["user"],
        "password": config["password"],
    }
    if include_database:
        connection_args["database"] = config["database"]

    return mysql_connector.connect(**connection_args)


def init_db():
    config = load_db_config()
    database_name = config["database"]

    with _connect(include_database=False) as conn:
        with conn.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{database_name}`")
        conn.commit()

    with _connect() as conn:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS violations (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    plate VARCHAR(64) NOT NULL,
                    timestamp DATETIME NOT NULL,
                    source VARCHAR(255) NOT NULL,
                    confidence FLOAT NULL,
                    snapshot TEXT NULL
                )
                """
            )
        conn.commit()


def get_records():
    init_db()
    with _connect() as conn:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute(
                """
                SELECT id, plate, timestamp, source, confidence, snapshot
                FROM violations
                ORDER BY timestamp DESC, id DESC
                """
            )
            return cursor.fetchall()


def get_records_by_plate(plate):
    init_db()
    with _connect() as conn:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute(
                """
                SELECT id, plate, timestamp, source, confidence, snapshot
                FROM violations
                WHERE plate = %s
                ORDER BY timestamp DESC, id DESC
                """,
                (plate,),
            )
            return cursor.fetchall()


def save_violation(plate, source, confidence, frame):
    init_db()
    plate = normalize_plate(plate) or "UNKNOWN"
    key = (source, plate)
    now = monotonic()

    if now - _last_saved.get(key, 0) < SAVE_COOLDOWN_SECONDS:
        return None

    _last_saved[key] = now
    timestamp = datetime.now()
    filename = f"{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}_{plate}.jpg"
    snapshot_path = SNAPSHOT_DIR / filename
    cv2.imwrite(str(snapshot_path), frame)

    with _connect() as conn:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO violations (plate, timestamp, source, confidence, snapshot)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (plate, timestamp, source, round(confidence, 3), str(snapshot_path)),
            )
            violation_id = cursor.lastrowid
        conn.commit()
        return violation_id


def normalize_plate(text):
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def read_plate(plate_img):
    if plate_img is None or plate_img.size == 0:
        return ""

    try:
        configure_tesseract()
        plate_img = cv2.resize(plate_img, None, fx=2, fy=2)
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(
           # image=plate_img,
            thresh,
            config="--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        )
        return normalize_plate(text)
    except Exception:
        return ""


def _clamp_box(box, frame):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def _detect_frame(frame, source_label):
    results = model(frame, verbose=False)
    saved = []

    for result in results:
        boxes = [box for box in result.boxes if float(box.conf[0]) >= CONFIDENCE_THRESHOLD]
        no_helmet_boxes = [box for box in boxes if int(box.cls[0]) == WITHOUT_HELMET_CLASS]
        plate_boxes = [box for box in boxes if int(box.cls[0]) == PLATE_CLASS]

        plate_texts = []
        for plate_box in plate_boxes:
            px1, py1, px2, py2 = _clamp_box(plate_box, frame)
            plate_crop = frame[py1:py2, px1:px2]
            plate_text = read_plate(plate_crop) or "UNKNOWN"
            plate_texts.append((plate_text, plate_box))
            cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 176, 0), 2)
            cv2.putText(frame, plate_text, (px1, max(24, py1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 176, 0), 2)

        for no_helmet_box in no_helmet_boxes:
            x1, y1, x2, y2 = _clamp_box(no_helmet_box, frame)
            confidence = float(no_helmet_box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (32, 32, 255), 3)
            cv2.putText(frame, "WITHOUT HELMET", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (32, 32, 255), 2)

            plate = plate_texts[0][0] if plate_texts else "UNKNOWN"
            violation_id = save_violation(plate, source_label, confidence, frame)
            if violation_id:
                saved.append({"id": violation_id, "plate": plate, "confidence": confidence})

    return frame, saved


def _jpeg_frame(frame):
    ok, buffer = cv2.imencode(".jpg", frame)
    if not ok:
        return b""
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"


def stream_detection(source, source_label="camera", on_complete=None):
    init_db()
    cap = cv2.VideoCapture(source)

    try:
        if not cap.isOpened():
            frame = _message_frame(f"Unable to open source: {source}")
            yield _jpeg_frame(frame)
            return

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame, _ = _detect_frame(frame, source_label)
            yield _jpeg_frame(frame)
    finally:
        cap.release()
        if on_complete:
            on_complete()


def _message_frame(message):
    frame = 255 * (cv2.UMat(360, 640, cv2.CV_8UC3).get())
    cv2.putText(frame, message[:52], (32, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    return frame


configure_tesseract()
