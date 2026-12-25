from pathlib import Path

import cv2
from PIL import Image
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES

detector = RFDETRNano()

for video in sorted(Path("data/meva").glob("*.avi")):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = int(round(fps * 10))  # look at one frame every 10 seconds
    index, counts, best = 0, [], (0, None)

    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                found = detector.predict(image, threshold=0.5)
                boxes = [
                    box for box, c in zip(found.xyxy, found.class_id)
                    if COCO_CLASSES[int(c)] == "person"
                ]
                counts.append(len(boxes))
                if len(boxes) > best[0]:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    best = (len(boxes), frame)
        index += 1
    cap.release()

    camera = video.name.split(".")[4]
    busy = sum(1 for n in counts if n > 0)
    print(f"{camera}: people in {busy}/{len(counts)} samples, "
          f"max at once {best[0]}")
    if best[1] is not None:
        cv2.imwrite(f"data/meva/preview_{camera}.jpg", best[1])