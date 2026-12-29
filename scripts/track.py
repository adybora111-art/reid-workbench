import csv
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from trackers import ByteTrackTracker

SECONDS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
TARGET_FPS = 5

camera = sys.argv[1]
video = next(Path("data/meva").glob(f"*.{camera}.*"))
cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(fps / TARGET_FPS))

final_dir = Path("data/tracks") / camera
out_dir = Path("data/tracks") / f"{camera}.partial"
shutil.rmtree(out_dir, ignore_errors=True)
out_dir.mkdir(parents=True)

detector = RFDETRNano()
tracker = ByteTrackTracker(frame_rate=fps / step,
                           track_activation_threshold=0.5,
                           high_conf_det_threshold=0.5)
writer, rows = None, []
start = time.perf_counter()


def draw(image, box, text, colour):
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(image, text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)


for index in range(int(SECONDS * fps)):  # the loop does the counting
    ok, frame = cap.read()
    if not ok:
        break
    if index % step != 0:
        continue

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    found = detector.predict(image, threshold=0.3)
    mask = np.array(
        [COCO_CLASSES[int(c)] == "person" for c in found.class_id],
        dtype=bool)
    tracked = tracker.update(found[mask])
    drawn = frame.copy()

    if tracked.tracker_id is not None:
        for box, tid, score in zip(
                tracked.xyxy, tracked.tracker_id, tracked.confidence):
            height, width = frame.shape[:2]
            x1, x2 = (min(max(0, int(v)), width) for v in box[0::2])
            y1, y2 = (min(max(0, int(v)), height) for v in box[1::2])
            if x2 <= x1 or y2 <= y1:  # nothing left inside the picture
                continue
            box = [x1, y1, x2, y2]
            if tid == -1:  # detected but not tracked: yellow
                draw(drawn, box, f"{score:.2f}", (0, 255, 255))
                continue
            rows.append([camera, int(tid), round(index / fps, 2),
                         *box, round(float(score), 3)])
            if score >= 0.5 and y2 - y1 >= 60:
                folder = out_dir / f"{int(tid):03d}"
                folder.mkdir(exist_ok=True)
                cv2.imwrite(str(folder / f"{index:06d}.jpg"),
                            frame[y1:y2, x1:x2])
            draw(drawn, box, f"#{tid}", (0, 255, 0))

    if writer is None:
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(
            str(out_dir / "tracked.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (w, h))
    writer.write(drawn)
    if index % (step * 25) == 0:
        print(f"{index / fps:.0f} s of video done "
              f"({time.perf_counter() - start:.0f} s elapsed)", flush=True)

cap.release()
if writer:
    writer.release()

with open(out_dir / "tracks.csv", "w", newline="") as f:
    csv.writer(f).writerows(
        [["camera", "track_id", "seconds", "x1", "y1", "x2", "y2", "score"]]
        + rows)

shutil.rmtree(final_dir, ignore_errors=True)
out_dir.rename(final_dir)

print(f"Track IDs: {len({r[1] for r in rows})}")
print(f"Total time: {time.perf_counter() - start:.0f} s")