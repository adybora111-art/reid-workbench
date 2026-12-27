"""Fine-tune OSNet-AIN on Market-1501 and compare before and after (Colab GPU).

The test identities are never used for training. The number of epochs is fixed
in advance, so the test set is not used to choose the model.
"""
import json
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DRIVE = Path(os.environ.get("REID_DIR", "/content/drive/MyDrive/reid-finetune"))
WORK = Path(os.environ.get("REID_WORK", "/content/market"))
EPOCHS = int(os.environ.get("REID_EPOCHS", 30))
HEAD_ONLY_EPOCHS = 2
BATCH = int(os.environ.get("REID_BATCH", 64))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

sys.path.insert(0, str(DRIVE))
from osnet_ain import osnet_ain_x1_0  # noqa: E402

NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TEST_TF = transforms.Compose(
    [transforms.Resize((256, 128)), transforms.ToTensor(), NORMALIZE])
TRAIN_TF = transforms.Compose([          # random changes so it can't memorise
    transforms.Resize((256, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.Pad(10),
    transforms.RandomCrop((256, 128)),
    transforms.ColorJitter(0.2, 0.15, 0.15),
    transforms.ToTensor(),
    NORMALIZE,
    transforms.RandomErasing(p=0.5),     # imitates partial occlusion
])


def parse(path):
    person, rest = path.name.split("_", 1)
    return int(person), int(rest[1])     # person id, camera id


class Images(Dataset):
    def __init__(self, files, transform, labels=None):
        self.files, self.transform, self.labels = files, transform, labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = self.transform(Image.open(self.files[i]).convert("RGB"))
        return image, (self.labels[i] if self.labels else 0)


def evaluate(model, queries, gallery):
    """Market-1501 single-query protocol, the same as evaluate_market.py."""
    model.eval()

    def embed(files):
        loader = DataLoader(Images(files, TEST_TF), batch_size=BATCH,
                            num_workers=2)
        with torch.inference_mode():
            return torch.cat([torch.nn.functional.normalize(
                model(x.to(DEVICE)).float(), dim=1).cpu()
                for x, _ in loader]).numpy()

    q, g = embed(queries), embed(gallery)
    g_person, g_camera = map(np.array, zip(*map(parse, gallery)))
    first, ap = [], []
    for vector, path in zip(q, queries):
        person, camera = parse(path)
        order = np.argsort(-(g @ vector))
        junk = (g_person[order] == -1) | (
            (g_person[order] == person) & (g_camera[order] == camera))
        matches = g_person[order][~junk] == person
        if matches.any():
            hits = np.flatnonzero(matches)
            first.append(hits[0])
            ap.append((np.arange(1, len(hits) + 1) / (hits + 1)).mean())
    first = np.array(first)
    result = {f"rank{k}": round(100 * float(np.mean(first < k)), 1)
              for k in (1, 5, 10)}
    result["mAP"] = round(100 * float(np.mean(ap)), 1)
    return result


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if not WORK.exists():
        print("Extracting Market-1501...")
        with zipfile.ZipFile(DRIVE / "Market-1501-v15.09.15.zip") as z:
            z.extractall(WORK)
    query_dir = next(WORK.rglob("query"))
    root = query_dir.parent
    queries = sorted(query_dir.glob("*.jpg"))
    gallery = sorted((root / "bounding_box_test").glob("*.jpg"))
    train = sorted((root / "bounding_box_train").glob("*.jpg"))
    people = sorted({parse(f)[0] for f in train})
    label_of = {p: i for i, p in enumerate(people)}
    labels = [label_of[parse(f)[0]] for f in train]
    overlap = set(people) & {parse(f)[0] for f in queries}
    assert not overlap, "Test people found in the training images"
    print(f"Device: {DEVICE}  train: {len(train)} images, "
          f"{len(people)} people  query: {len(queries)}  "
          f"gallery: {len(gallery)}")

    # Start from the same weights your laptop uses
    model = osnet_ain_x1_0(num_classes=len(people), pretrained=False,
                           loss="softmax")
    state = torch.load(DRIVE / "osnet_ain_safe.pt", map_location="cpu",
                       weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    own = model.state_dict()
    good = {k: v for k, v in state.items()
            if k in own and v.shape == own[k].shape
            and not k.startswith("classifier.")}
    missing = [k for k in own
               if k not in good and not k.startswith("classifier.")]
    assert not missing, f"Weights did not load: {missing[:3]}"
    model.load_state_dict(good, strict=False)
    model.to(DEVICE)

    print("Evaluating BEFORE fine-tuning...")
    before = evaluate(model, queries, gallery)
    print("BEFORE:", before)

    loader = DataLoader(Images(train, TRAIN_TF, labels), batch_size=BATCH,
                        shuffle=True, num_workers=2, drop_last=True)
    head = list(model.classifier.parameters())
    body = [p for n, p in model.named_parameters()
            if not n.startswith("classifier.")]
    optimiser = torch.optim.Adam(
        [{"params": body, "lr": 3.5e-4}, {"params": head, "lr": 3.5e-3}],
        weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda e: 0.5 * (1 + math.cos(math.pi * e / EPOCHS)))
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")

    for epoch in range(EPOCHS):
        start, total, correct, seen = time.time(), 0.0, 0, 0
        model.train()
        frozen = epoch < HEAD_ONLY_EPOCHS  # train only the new classifier first
        for p in body:
            p.requires_grad = not frozen
        if frozen:
            model.eval()
            model.classifier.train()
        for images, target in loader:
            images, target = images.to(DEVICE), target.to(DEVICE)
            optimiser.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                if frozen:
                    logits = model.classifier(model(images))
                else:
                    logits = model(images)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += loss.item() * len(target)
            correct += (logits.argmax(1) == target).sum().item()
            seen += len(target)
        schedule.step()
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / seen:.3f}  "
              f"train accuracy {100 * correct / seen:.1f}%  "
              f"{time.time() - start:.0f} s", flush=True)
        torch.save(model.state_dict(), DRIVE / "osnet_ain_market_ft.pt")

    print("Evaluating AFTER fine-tuning...")
    after = evaluate(model, queries, gallery)
    print("BEFORE:", before)
    print("AFTER: ", after)
    (DRIVE / "finetune_results.json").write_text(json.dumps(
        {"before": before, "after": after, "epochs": EPOCHS}, indent=2))


if __name__ == "__main__":
    main()
