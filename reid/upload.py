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
                jobs[camera] = {"state": "running", "message": message}
                subprocess.run([sys.executable, "-m", *args], check=True,
                               stdout=log, stderr=subprocess.STDOUT)
        jobs[camera] = {"state": "done", "message": "Ready to search"}
    except Exception:
        # Remove the half-finished work so the name can be used again
        video.unlink(missing_ok=True)
        shutil.rmtree(Path("data/tracks") / camera, ignore_errors=True)
        jobs[camera] = {"state": "failed",
                        "message": f"Processing failed. See {log_path}"}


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
        capture.release()
        if not readable:
            incoming.unlink()
            raise HTTPException(400, "That file can't be read as a video")
        video = VIDEO_DIR / f"upload.{camera}.video{extension}"
        incoming.replace(video)

        jobs[camera] = {"state": "running", "message": "Starting"}
        threading.Thread(target=run_job, args=(camera, video, seconds),
                         daemon=True).start()
    return jobs[camera]


@router.get("/jobs/{camera}")
def job_status(camera: str):
    if camera not in jobs:
        raise HTTPException(404, "No job for that camera")
    return jobs[camera]
