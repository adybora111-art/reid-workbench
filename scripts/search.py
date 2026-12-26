import sys
from pathlib import Path

import cv2
import numpy as np

query_camera, query_id, target_camera = (
    sys.argv[1], int(sys.argv[2]), sys.argv[3])


def load(camera):
    d = np.load(Path("data/tracks") / camera / "embeddings.npz")
    return d["ids"].tolist(), d["vectors"], d["times"]


def clock(seconds):
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def tile(camera, tid, text):
    crops = (Path("data/tracks") / camera / f"{tid:03d}").glob("*.jpg")
    best = max((cv2.imread(str(c)) for c in crops), key=lambda im: im.size)
    canvas = np.full((300, 180, 3), 255, np.uint8)
    canvas[35:291, 26:154] = cv2.resize(best, (128, 256))
    cv2.putText(canvas, text, (5, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return canvas


q_ids, q_vectors, q_times = load(query_camera)
if query_id not in q_ids:
    raise SystemExit(f"#{query_id} has no embedding in {query_camera}")
i = q_ids.index(query_id)
ids, vectors, times = load(target_camera)

results = []
for tid, vector, (first, last) in zip(ids, vectors, times):
    if query_camera == target_camera:
        # One person can't be two tracks at the same time
        if first <= q_times[i][1] and last >= q_times[i][0]:
            continue
    results.append((float(q_vectors[i] @ vector), tid, first, last))
results.sort(reverse=True)

tiles = [tile(query_camera, query_id, f"QUERY #{query_id}")]
for rank, (score, tid, first, last) in enumerate(results[:5], start=1):
    print(f"{rank}. #{tid}  similarity {score:.3f}  "
          f"{clock(first)}-{clock(last)}")
    tiles.append(tile(target_camera, tid, f"#{tid}  {score:.3f}"))

name = f"data/tracks/search_{query_camera}_{query_id}_in_{target_camera}.jpg"
cv2.imwrite(name, np.hstack(tiles))
print("Saved", name)
