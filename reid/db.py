"""SQLite storage for videos, tracks and human review decisions."""
import hashlib
import sqlite3
import sys
from pathlib import Path

import numpy as np

DB_PATH = Path("data/reid.db")
MODEL_VERSION = "osnet_ain_x1_0_msmt17"

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY,
    camera TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS tracks (
    id INTEGER PRIMARY KEY,
    video_id INTEGER NOT NULL REFERENCES videos(id),
    track_no INTEGER NOT NULL,
    first_s REAL NOT NULL,
    last_s REAL NOT NULL,
    embedding BLOB NOT NULL,
    model_version TEXT NOT NULL,
    UNIQUE (video_id, track_no, model_version)
);
CREATE TABLE IF NOT EXISTS jobs (
    camera TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    query_track_id INTEGER NOT NULL REFERENCES tracks(id),
    candidate_track_id INTEGER NOT NULL REFERENCES tracks(id),
    score REAL NOT NULL,
    decision TEXT NOT NULL
        CHECK (decision IN ('confirmed', 'rejected', 'unsure')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(path=DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True); conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_saved(ids, vectors, times):
    """Stop bad data before it reaches the database."""
    if not (len(ids) == len(vectors) == len(times) > 0):
        raise ValueError("IDs, vectors and times must be the same length")
    if vectors.shape[1:] != (512,) or not np.isfinite(vectors).all():
        raise ValueError("Embeddings must be 512 finite numbers")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3):
        raise ValueError("Embeddings must have length 1")
    if any(first < 0 or last < first for first, last in times):
        raise ValueError("Invalid time range")


def import_camera(conn, camera):
    video = next(Path("data/meva").glob(f"*.{camera}.*"))
    saved = np.load(Path("data/tracks") / camera / "embeddings.npz")
    check_saved(saved["ids"], saved["vectors"], saved["times"])
    sha = file_hash(video)
    if conn.execute("SELECT 1 FROM videos WHERE sha256 = ?",
                    (sha,)).fetchone():
        print(f"{camera}: already imported, skipped")
        return
    with conn:  # all rows are saved, or none
        video_id = conn.execute(
            "INSERT INTO videos (camera, filename, sha256) VALUES (?, ?, ?)",
            (camera, video.name, sha)).lastrowid
        for tid, vector, (first, last) in zip(
                saved["ids"], saved["vectors"], saved["times"]):
            conn.execute(
                "INSERT INTO tracks (video_id, track_no, first_s, last_s,"
                " embedding, model_version) VALUES (?, ?, ?, ?, ?, ?)",
                (video_id, int(tid), float(first), float(last),
                 vector.astype(np.float32).tobytes(), MODEL_VERSION))
    print(f"{camera}: imported {len(saved['ids'])} tracks")


if __name__ == "__main__":
    connection = connect()
    for name in sys.argv[1:]:
        import_camera(connection, name)
    total = connection.execute("SELECT COUNT(*) FROM tracks").fetchone()[0]
    print(f"Tracks in database: {total}")
    connection.close()
