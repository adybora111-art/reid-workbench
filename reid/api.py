"""HTTP API for browsing tracks, searching and saving review decisions."""
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from reid.db import connect
from reid.upload import router

app = FastAPI(title="Re-ID Workbench")
app.include_router(router)

TRACKS = """SELECT t.id, v.camera, t.track_no, t.first_s, t.last_s,
                   t.embedding, t.model_version, t.video_id
            FROM tracks t JOIN videos v ON v.id = t.video_id"""


def query(sql, args=()):
    conn = connect()
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def get_track(track_id):
    rows = query(TRACKS + " WHERE t.id = ?", (track_id,))
    if not rows:
        raise HTTPException(404, f"Track {track_id} not found")
    return rows[0]


def summary(row):
    return {"id": row[0], "camera": row[1], "track_no": row[2],
            "first_s": row[3], "last_s": row[4]}


@app.get("/cameras")
def list_cameras():
    return [r[0] for r in query("SELECT DISTINCT camera FROM videos"
                                " ORDER BY camera")]


@app.get("/tracks")
def list_tracks(camera: str):
    rows = query(TRACKS + " WHERE v.camera = ? ORDER BY t.track_no", (camera,))
    return [summary(r) for r in rows]


@app.get("/search")
def search(track_id: int, camera: str | None = None, limit: int = 8,
           cameras: str | None = None):
    q = get_track(track_id)
    q_vector = np.frombuffer(q[5], np.float32)
    # Only compare vectors that came from the same model.
    # With no camera given, search every other video.
    where, args = " WHERE t.model_version = ? AND t.id != ?", [q[6], track_id]
    if camera:
        where, args = where + " AND v.camera = ?", args + [camera]
    else:
        where, args = where + " AND t.video_id != ?", args + [q[7]]
    if cameras is not None:  # only the cameras in the current case
        names = cameras.split(",")
        where += f" AND v.camera IN ({','.join('?' * len(names))})"
        args += names
    rows = query(TRACKS + where, args)
    results = []
    for r in rows:
        # In one video, a person can't be two tracks at the same time
        if r[7] == q[7] and r[3] <= q[4] and r[4] >= q[3]:
            continue
        score = float(q_vector @ np.frombuffer(r[5], np.float32))
        results.append({**summary(r), "score": round(score, 3)})
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:max(1, min(limit, 20))]


@app.get("/tracks/{track_id}/image")
def track_image(track_id: int):
    row = get_track(track_id)
    folder = Path("data/tracks") / row[1] / f"{row[2]:03d}"
    crops = list(folder.glob("*.jpg"))
    if not crops:
        raise HTTPException(404, "No image for this track")
    return FileResponse(max(crops, key=lambda p: p.stat().st_size))


class Review(BaseModel):
    query_track_id: int
    candidate_track_id: int
    decision: Literal["confirmed", "rejected", "unsure"]


@app.post("/reviews", status_code=201)
def add_review(review: Review):
    q = get_track(review.query_track_id)
    c = get_track(review.candidate_track_id)
    if q[0] == c[0] or q[6] != c[6]:
        raise HTTPException(400, "These two tracks can't be compared")
    # The server works out the score; the browser can't supply it
    score = float(np.frombuffer(q[5], np.float32)
                  @ np.frombuffer(c[5], np.float32))
    conn = connect()
    with conn:
        new_id = conn.execute(
            "INSERT INTO reviews (query_track_id, candidate_track_id, score,"
            " decision) VALUES (?, ?, ?, ?)",
            (q[0], c[0], score, review.decision)).lastrowid
    conn.close()
    return {"id": new_id, "score": round(score, 3)}


@app.get("/reviews")
def list_reviews():
    rows = query("SELECT id, query_track_id, candidate_track_id, score,"
                 " decision, created_at FROM reviews ORDER BY id")
    keys = ("id", "query_track_id", "candidate_track_id", "score",
            "decision", "created_at")
    return [dict(zip(keys, r)) for r in rows]
