import sys
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageOps
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from torchvision import transforms

sys.path.insert(0, "third_party")
from osnet_ain import osnet_ain_x1_0

# 1. Find the most confident person and crop them
frame = cv2.imread("data/test.jpg")
if frame is None:
    raise SystemExit("Could not read data/test.jpg")
image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
found = RFDETRNano().predict(image, threshold=0.5)
people = [
    (score, box)
    for box, class_id, score in zip(found.xyxy, found.class_id, found.confidence)
    if COCO_CLASSES[int(class_id)] == "person"
]
if not people:
    raise SystemExit("No person found")
box = max(people, key=lambda p: p[0])[1]
crop = image.crop(tuple(map(int, box)))

# 2. Load the Re-ID weights and check that they really loaded
model = osnet_ain_x1_0(num_classes=1, pretrained=False)
path = Path("models/osnet_ain_safe.pt")
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
state = checkpoint.get("state_dict", checkpoint)
state = {k.removeprefix("module."): v for k, v in state.items()}
own = model.state_dict()
good = {k: v for k, v in state.items() if k in own and v.shape == own[k].shape}
bad = [k for k in own if k not in good and not k.startswith("classifier.")]
if bad:
    raise SystemExit(f"{len(bad)} layers did not load, e.g. {bad[:3]}")
model.load_state_dict(good, strict=False)
model.eval()

# 3. Prepare the crop the way the model expects
prepare = transforms.Compose([
    transforms.Resize((256, 128)),  # height, width
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def embed(picture):
    with torch.inference_mode():
        vector = model(prepare(picture).unsqueeze(0))
    return torch.nn.functional.normalize(vector, dim=1)[0]

a = embed(crop)
b = embed(ImageOps.mirror(crop))
print("Embedding size:", a.shape[0])
print("First 5 numbers:", a[:5].tolist())
print("Similarity with mirrored crop:", round(float(a @ b), 3))