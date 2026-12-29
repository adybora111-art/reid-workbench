"""Tests for the database, API and upload rules. No ML models are needed.

Each test runs in a temporary folder, so your real data is never touched.
The vectors are small hand-made values, so the right answer is known.
"""
import subprocess

import numpy as np
import pytest
from fastapi.testclient import TestClient

from reid import upload
from reid.api import app
from reid.db import connect, import_camera


def unit(*values):
    vector = np.zeros(512, np.float32)
    vector[:len(values)] = values
    return vector / np.linalg.norm(vector)


def add_camera(camera, vectors, times):
    video = f"data/meva/a.{camera}.r.avi"
    with open(video, "w") as f:
        f.write(camera)
    folder = f"data/tracks/{camera}"
    upload.Path(folder).mkdir(parents=True)
    np.savez(f"{folder}/embeddings.npz", ids=list(range(len(vectors))),
             vectors=vectors, times=times)
    conn = connect()
    import_camera(conn, camera)
    conn.close()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/meva").mkdir(parents=True)
    # Camera A: tracks 1 and 2. Tracks 1 and 2 are visible at the same time.
    add_camera("A", [unit(1), unit(1, 0.1)], [(0, 10), (5, 15)])
    # Camera B: tracks 3 and 4. Track 3 looks most like track 1.
    add_camera("B", [unit(1, 0.2), unit(0, 1)], [(0, 10), (20, 30)])
    upload.jobs.clear()
    return TestClient(app)


def test_search_ranks_the_most_similar_first(client):
    results = client.get("/search?track_id=1&camera=B").json()
    assert [r["id"] for r in results] == [3, 4]
    assert results[0]["score"] > results[1]["score"]


def test_same_camera_search_skips_people_seen_at_the_same_time(client):
    assert client.get("/search?track_id=1&camera=A").json() == []


def test_unknown_track_gives_404(client):
    assert client.get("/search?track_id=99&camera=B").status_code == 404


def test_review_is_saved_with_a_server_calculated_score(client):
    body = {"query_track_id": 1, "candidate_track_id": 3,
            "decision": "confirmed", "score": 0.0001}
    assert client.post("/reviews", json=body).status_code == 201
    saved = client.get("/reviews").json()
    assert saved[0]["decision"] == "confirmed"
    assert saved[0]["score"] > 0.9  # the value sent by the client is ignored


def test_invalid_reviews_are_rejected(client):
    same = {"query_track_id": 1, "candidate_track_id": 1,
            "decision": "confirmed"}
    wrong = {"query_track_id": 1, "candidate_track_id": 3, "decision": "yes"}
    assert client.post("/reviews", json=same).status_code == 400
    assert client.post("/reviews", json=wrong).status_code == 422


def test_importing_the_same_video_twice_adds_nothing(client):
    conn = connect()
    import_camera(conn, "A")
    assert conn.execute("SELECT COUNT(*) FROM tracks").fetchone()[0] == 4
    conn.close()


@pytest.mark.parametrize("camera,filename,status", [
    ("bad.name", "v.mp4", 400),   # unsafe camera name
    ("C", "notes.txt", 400),      # not a video type
    ("C", "broken.mp4", 400),     # unreadable video
    ("A", "v.mp4", 409),          # name used by other footage
])
def test_bad_uploads_are_rejected(client, camera, filename, status):
    response = client.post("/upload", data={"camera": camera},
                           files={"file": (filename, b"not a video")})
    assert response.status_code == status


def test_failed_processing_cleans_up(client, monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "step")

    monkeypatch.setattr(upload.subprocess, "run", fail)
    video = tmp_path / "data/meva/upload.C.video.mp4"
    video.write_bytes(b"x")
    upload.run_job("C", video, 5)
    assert upload.jobs["C"]["state"] == "failed"
    assert not video.exists()


def test_uploading_known_footage_reuses_saved_results(client):
    response = client.post("/upload", data={"camera": "Again"},
                           files={"file": ("v.mp4", b"A")})
    assert response.json()["state"] == "done"
    assert response.json()["camera"] == "A"


def test_search_can_be_limited_to_the_cameras_in_a_case(client):
    assert client.get("/search?track_id=1&cameras=A").json() == []
    assert len(client.get("/search?track_id=1&cameras=A,B").json()) == 2


def test_oversized_upload_is_rejected_and_removed(client, monkeypatch, tmp_path):
    monkeypatch.setattr(upload, "MAX_BYTES", 10)
    response = client.post("/upload", data={"camera": "C"},
                           files={"file": ("v.mp4", b"x" * 100)})
    assert response.status_code == 413
    assert not (tmp_path / "data/incoming.mp4").exists()


def test_bad_embeddings_are_not_imported(client):
    with pytest.raises(ValueError):
        add_camera("C", [np.ones(512, np.float32)], [(0, 1)])


def test_job_cut_off_by_a_restart_is_reported(client, tmp_path):
    upload.set_job("C", "running", "Detecting")
    video = tmp_path / "data/meva/upload.C.video.mp4"
    video.write_bytes(b"x")
    upload.jobs.clear()  # what a restart does to the memory
    assert client.get("/jobs/C").json()["state"] == "failed"
    assert not video.exists()


def test_delete_camera_removes_results_but_keeps_source_video(client, tmp_path):
    client.post("/reviews", json={"query_track_id": 1, "candidate_track_id": 3,
                                  "decision": "unsure"})
    assert client.delete("/cameras/B").status_code == 200
    assert client.get("/cameras").json() == ["A"]
    assert client.get("/reviews").json() == []
    assert not (tmp_path / "data/tracks/B").exists()
    assert (tmp_path / "data/meva/a.B.r.avi").exists()
    assert client.delete("/cameras/B").status_code == 404
