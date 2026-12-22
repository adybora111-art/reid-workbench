import time

import cv2
from PIL import Image
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES

# 1. Read the photo
frame = cv2.imread("data/test.jpg")
if frame is None:
    raise SystemExit("Could not read data/test.jpg")

# 2. OpenCV stores colours as BGR, but the model expects RGB
image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

# 3. Load the pretrained model and run it
model = RFDETRNano()
start = time.perf_counter()
detections = model.predict(image, threshold=0.5)
seconds = time.perf_counter() - start

# 4. Keep only people and draw their boxes
count = 0
for box, class_id, score in zip(
    detections.xyxy, detections.class_id, detections.confidence
):
    if COCO_CLASSES[int(class_id)] != "person":
        continue
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    print(f"person: score={score:.2f} box=({x1}, {y1}, {x2}, {y2})")
    count += 1

cv2.imwrite("data/result.jpg", frame)
print(f"People found: {count}")
print(f"Inference time: {seconds:.2f} s")