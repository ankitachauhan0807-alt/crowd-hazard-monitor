import sqlite3
from datetime import datetime
from config import DB_PATH


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.executescript("""
    CREATE TABLE IF NOT EXISTS CCTV_Camera (
        camera_id TEXT PRIMARY KEY,
        status TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS Person (
        record_id INTEGER PRIMARY KEY AUTOINCREMENT,
        person_id INTEGER NOT NULL,
        camera_id TEXT NOT NULL,
        frame_number INTEGER NOT NULL,
        coordinate_x REAL NOT NULL,
        coordinate_y REAL NOT NULL,
        FOREIGN KEY (camera_id) REFERENCES CCTV_Camera(camera_id)
    );

    CREATE TABLE IF NOT EXISTS Heatmap (
        heatmap_id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id TEXT NOT NULL,
        region_density TEXT NOT NULL,
        high_density_areas INTEGER NOT NULL,
        time_stamp TEXT NOT NULL,
        FOREIGN KEY (camera_id) REFERENCES CCTV_Camera(camera_id)
    );

    CREATE TABLE IF NOT EXISTS Anomaly (
        anomaly_id INTEGER PRIMARY KEY AUTOINCREMENT,
        type TEXT NOT NULL,
        severity TEXT NOT NULL,
        time_stamp TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS Authority (
        authority_id TEXT PRIMARY KEY,
        contact_info TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS Alert (
        alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
        anomaly_id INTEGER NOT NULL,
        authority_id TEXT NOT NULL,
        alert_type TEXT NOT NULL,
        alert_time TEXT NOT NULL,
        FOREIGN KEY (anomaly_id) REFERENCES Anomaly(anomaly_id),
        FOREIGN KEY (authority_id) REFERENCES Authority(authority_id)
    );
    """)

    cursor.execute(
        "INSERT OR IGNORE INTO CCTV_Camera (camera_id, status) VALUES (?, ?)",
        ("CAM_01", "ACTIVE"),
    )
    cursor.execute(
        "INSERT OR IGNORE INTO Authority (authority_id, contact_info) VALUES (?, ?)",
        ("AUTH_CONTROL_ROOM", "controlroom@safety-dept.gov.in | +91-112"),
    )

    conn.commit()
    conn.close()


def log_alert(anomaly_type: str, severity: str, alert_type: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        "INSERT INTO Anomaly (type, severity, time_stamp) VALUES (?, ?, ?)",
        (anomaly_type, severity, now),
    )
    anomaly_id = cursor.lastrowid

    cursor.execute(
        "INSERT INTO Alert (anomaly_id, authority_id, alert_type, alert_time) VALUES (?, ?, ?, ?)",
        (anomaly_id, "AUTH_CONTROL_ROOM", alert_type, now),
    )
    conn.commit()
    conn.close()


def get_recent_alerts(limit=10):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT a.alert_id, a.alert_type, an.severity, a.alert_time
        FROM Alert a
        JOIN Anomaly an ON a.anomaly_id = an.anomaly_id
        ORDER BY a.alert_id DESC LIMIT ?
        """,
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {"id": r[0], "message": r[1], "severity": r[2], "time": r[3]}
        for r in rows
    ]
