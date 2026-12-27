"""Upload a video, then run tracking, embedding and import in the background."""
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
        conn = connect()
        names = {r[0].lower() for r in conn.execute("SELECT camera FROM videos")}
        hashes = {r[0] for r in conn.execute("SELECT sha256 FROM videos")}
        conn.close()
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        if camera.lower() in names or any(VIDEO_DIR.glob(f"*.{camera}.*")):
            raise HTTPException(409, "That camera name is already used")

        video = VIDEO_DIR / f"upload.{camera}.video{extension}"
        with open(video, "wb") as out:
            shutil.copyfileobj(file.file, out)

        capture = cv2.VideoCapture(str(video))
        readable = capture.read()[0]
        capture.release()
        problem = None
        if not readable:
            problem = "That file can't be read as a video"
        elif file_hash(video) in hashes:
            problem = "This video has already been imported"
        if problem:
            video.unlink()
            raise HTTPException(400, problem)

        jobs[camera] = {"state": "running", "message": "Starting"}
        threading.Thread(target=run_job, args=(camera, video, seconds),
                         daemon=True).start()
    return jobs[camera]


@router.get("/jobs/{camera}")
def job_status(camera: str):
    if camera not in jobs:
        raise HTTPException(404, "No job for that camera")
    return jobs[camera]
