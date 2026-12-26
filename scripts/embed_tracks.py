import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from reid.embedder import PersonEmbedder

camera = sys.argv[1]
folder = Path("data/tracks") / camera
video = next(Path("data/meva").glob(f"*.{camera}.*.avi"))
fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30

with open(folder / "tracks.csv") as f:
    rows = list(csv.DictReader(f))
frames = {}
for r in rows:
    box = [int(r[k]) for k in ("x1", "y1", "x2", "y2")]
    frames.setdefault(float(r["seconds"]), {})[int(r["track_id"])] = box


def hidden(box, others):
    """Largest share of this box covered by someone standing in front."""
    x1, y1, x2, y2 = box
    worst = 0.0
    for a1, b1, a2, b2 in others:
        if b2 <= y2:  # their feet are not lower, so likely not in front
            continue
        w = max(0, min(x2, a2) - max(x1, a1))
        h = max(0, min(y2, b2) - max(y1, b1))
        worst = max(worst, w * h / max(1, (x2 - x1) * (y2 - y1)))
    return worst


embedder = PersonEmbedder()
ids, vectors, times, tiles = [], [], [], []

for track in sorted(p for p in folder.iterdir() if p.is_dir()):
    tid = int(track.name)
    good = []
    for crop in sorted(track.glob("*.jpg")):
        seconds = round(int(crop.stem) / fps, 2)
        people = frames.get(seconds, {})
        if tid not in people:
            continue
        others = [b for other, b in people.items() if other != tid]
        if hidden(people[tid], others) <= 0.3:
            good.append((crop, seconds))
    if len(good) < 3:  # too little evidence
        continue

    # Up to 20 crops, spread across the whole track
    picks = np.linspace(0, len(good) - 1, min(20, len(good))).astype(int)
    images = [Image.open(good[i][0]).convert("RGB") for i in picks]
    batch = torch.stack([embedder.prepare(im) for im in images])
    with torch.inference_mode():
        out = torch.nn.functional.normalize(embedder.model(batch), dim=1)
    pooled = torch.nn.functional.normalize(out.mean(dim=0), dim=0)

    ids.append(tid)
    vectors.append(pooled.numpy())
    times.append((good[0][1], good[-1][1]))

    best = max(images, key=lambda im: im.width * im.height)
    tile = np.full((300, 150, 3), 255, np.uint8)
    tile[30:286, 11:139] = cv2.cvtColor(
        np.array(best.resize((128, 256))), cv2.COLOR_RGB2BGR)
    cv2.putText(tile, f"#{tid}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    tiles.append(tile)

if not ids:
    raise SystemExit("No track had enough clear crops")

np.savez(folder / "embeddings.npz", ids=ids, vectors=vectors, times=times)
while len(tiles) % 8:
    tiles.append(np.full((300, 150, 3), 255, np.uint8))
sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
cv2.imwrite(str(folder / "gallery.jpg"), sheet)
print(f"{camera}: {len(ids)} people tracks embedded")