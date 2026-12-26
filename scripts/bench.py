import time

import cv2
import torch
from PIL import Image
from rfdetr import RFDETRNano

cap = cv2.VideoCapture(
    next(__import__("glob").iglob("data/meva/*.G299.*.avi")))
ok, frame = cap.read()
image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

model = RFDETRNano()
model.predict(image, threshold=0.3)  # warm-up, not timed

start = time.perf_counter()
for _ in range(10):
    model.predict(image, threshold=0.3)
print(f"Seconds per frame: {(time.perf_counter() - start) / 10:.2f}")
print(f"CPU threads used by PyTorch: {torch.get_num_threads()}")