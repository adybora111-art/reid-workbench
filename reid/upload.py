"""Upload a video, then run tracking, embedding and import in the background."""
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from reid.db import connect, file_hash

router = APIRouter()
VIDEO_DIR = Path("data/meva")
ALLOWED = {".mp4", ".avi", ".mov", ".mkv"}
MAX_BYTES = int(os.environ.get("REID_MAX_UPLOAD_MB", 500)) * 1024 * 1024
jobs = {}  # camera -> status; kept in memory, so a restart clears it
lock = threading.Lock()


def set_job(camera, state, message):
    """Keep the status in memory and in the database."""
    jobs[camera] = {"state": state, "message": message}
    conn = connect()
    with conn:
        conn.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?)",
                     (camera, state, message))
    conn.close()


def recover():
    """Jobs marked running with no worker were cut off by a restart."""
    conn = connect()
    rows = conn.execute(
        "SELECT camera FROM jobs WHERE state = 'running'").fetchall()
    saved = {r[0] for r in conn.execute("SELECT camera FROM videos")}
    conn.close()
    for (camera,) in rows:
        if camera in jobs:
            continue
        if camera in saved:
            set_job(camera, "done", "Ready to search")
            continue
        for video in VIDEO_DIR.glob(f"upload.{camera}.video.*"):
            video.unlink()
        for name in (camera, f"{camera}.partial"):
            shutil.rmtree(Path("data/tracks") / name, ignore_errors=True)
        set_job(camera, "failed", "Interrupted by a restart. Upload again")


def run_job(camera, video, seconds):
    steps = [
        ("Detecting and tracking people", ["scripts.track", camera, str(seconds)]),
        ("Creating embeddings", ["scripts.embed_tracks", camera]),
        ("Saving to the database", ["reid.db", camera]),
    ]
    log_path = Path("data/jobs") / f"{camera}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "w") as log:
            for message, args in steps:
                set_job(camera, "running", message)
                subprocess.run([sys.executable, "-m", *args], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        set_job(camera, "done", "Ready to search")
    except Exception:
        # Remove the half-finished work so the name can be used again
        video.unlink(missing_ok=True)
        shutil.rmtree(Path("data/tracks") / camera, ignore_errors=True)
        shutil.rmtree(Path("data/tracks") / f"{camera}.partial",
                      ignore_errors=True)
        set_job(camera, "failed", f"Processing failed. See {log_path}")


@router.post("/upload", status_code=202)
def upload(camera: str = Form(...), seconds: int = Form(60),
           file: UploadFile = File(...)):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", camera):
        raise HTTPException(400, "Use letters, numbers, - or _ for the name")
    if not 1 <= seconds <= 3600:
        raise HTTPException(400, "Seconds must be between 1 and 3600")
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED:
        raise HTTPException(400, "Choose an mp4, avi, mov or mkv video")

    with lock:  # one video at a time keeps the laptop usable
        if any(job["state"] == "running" for job in jobs.values()):
            raise HTTPException(409, "Another video is still processing")
        recover()
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        incoming = Path("data") / f"incoming{extension}"
        with open(incoming, "wb") as out:
            size = 0
            while block := file.file.read(1024 * 1024):
                size += len(block)
                if size > MAX_BYTES:
                    break
                out.write(block)
        if size > MAX_BYTES:
            incoming.unlink()
            raise HTTPException(
                413, f"Video is larger than {MAX_BYTES // 1024 // 1024} MB")

        conn = connect()
        names = {r[0].lower() for r in conn.execute("SELECT camera FROM videos")}
        known = conn.execute("SELECT camera FROM videos WHERE sha256 = ?",
                             (file_hash(incoming),)).fetchone()
        conn.close()
        if known:  # same footage as before: reuse the saved results
            incoming.unlink()
            return {"state": "done", "camera": known[0],
                    "message": "Processed earlier, saved results loaded"}
        if camera.lower() in names or any(VIDEO_DIR.glob(f"*.{camera}.*")):
            incoming.unlink()
            raise HTTPException(409, "That camera name is already used")

        capture = cv2.VideoCapture(str(incoming))
        readable = capture.read()[0]
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        capture.release()
        if not readable:
            incoming.unlink()
            raise HTTPException(400, "That file can't be read as a video")
        if max(width, height) > 3840:
            incoming.unlink()
            raise HTTPException(400, "Videos above 4K are not supported")
        video = VIDEO_DIR / f"upload.{camera}.video{extension}"
        incoming.replace(video)

        set_job(camera, "running", "Starting")
        threading.Thread(target=run_job, args=(camera, video, seconds),
                         daemon=True).start()
    return jobs[camera]


@router.get("/jobs/{camera}")
def job_status(camera: str):
    if camera not in jobs:
        recover()
    if camera in jobs:
        return jobs[camera]
    conn = connect()
    row = conn.execute("SELECT state, message FROM jobs WHERE camera = ?",
                       (camera,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(404, "No job for that camera")
    return {"state": row[0], "message": row[1]}
