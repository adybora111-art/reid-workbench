"""Remove practice uploads (names starting with test or demo) for a retake."""
import shutil
from pathlib import Path

from reid.db import connect

conn = connect()
rows = conn.execute("SELECT id, camera FROM videos").fetchall()
practice = [(i, c) for i, c in rows if c.lower().startswith(("test", "demo"))]
with conn:
    for video_id, camera in practice:
        ids = "SELECT id FROM tracks WHERE video_id = ?"
        conn.execute(f"DELETE FROM reviews WHERE query_track_id IN ({ids})"
                     f" OR candidate_track_id IN ({ids})", (video_id, video_id))
        conn.execute("DELETE FROM tracks WHERE video_id = ?", (video_id,))
        conn.execute("DELETE FROM videos WHERE id = ?", (video_id,))
conn.close()

names = {c for _, c in practice}
# also catch half-finished uploads that never reached the database
for video in Path("data/meva").glob("upload.*.video.*"):
    camera = video.name.split(".")[1]
    if camera.lower().startswith(("test", "demo")):
        names.add(camera)
        video.unlink()
for camera in names:
    shutil.rmtree(Path("data/tracks") / camera, ignore_errors=True)
print("Removed:", ", ".join(sorted(names)) or "nothing to remove")
