import sys
from functools import cached_property
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party"))
from osnet_ain import osnet_ain_x1_0


class PersonEmbedder:
    def __init__(self):
        # The detector is loaded only if crop_person() is used
        self.model = osnet_ain_x1_0(num_classes=1, pretrained=False)
        state = torch.load(ROOT / "models" / "osnet_ain_safe.pt",
                           map_location="cpu", weights_only=True)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        own = self.model.state_dict()
        good = {k: v for k, v in state.items()
                if k in own and v.shape == own[k].shape}
        bad = [k for k in own
               if k not in good and not k.startswith("classifier.")]
        if bad:
            raise RuntimeError(f"{len(bad)} layers did not load")
        self.model.load_state_dict(good, strict=False)
        self.model.eval()
        self.prepare = transforms.Compose([
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])

    @cached_property
    def detector(self):
        from rfdetr import RFDETRNano
        return RFDETRNano()

    def crop_person(self, path):
        from rfdetr.assets.coco_classes import COCO_CLASSES
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not read {path}")
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = self.detector.predict(image, threshold=0.5)
        people = [
            (score, box) for box, class_id, score
            in zip(found.xyxy, found.class_id, found.confidence)
            if COCO_CLASSES[int(class_id)] == "person"
        ]
        if not people:
            raise ValueError(f"No person found in {path}")
        box = max(people, key=lambda p: p[0])[1]
        return image.crop(tuple(map(int, box)))

    def embed(self, crop):
        with torch.inference_mode():
            vector = self.model(self.prepare(crop).unsqueeze(0))
        return torch.nn.functional.normalize(vector, dim=1)[0]