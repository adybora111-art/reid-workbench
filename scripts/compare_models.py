"""Compare the original and fine-tuned models on the MEVA tracks.

Both models get exactly the same crops. Nothing in the app or database changes.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, "third_party")
from osnet_ain import osnet_ain_x1_0  # noqa: E402

PREPARE = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load(path):
    model = osnet_ain_x1_0(num_classes=1, pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    own = model.state_dict()
    good = {k: v for k, v in state.items()
            if k in own and v.shape == own[k].shape}
    bad = [k for k in own if k not in good and not k.startswith("classifier.")]
    if bad:
        raise SystemExit(f"{path}: {len(bad)} layers did not load")
    model.load_state_dict(good, strict=False)
    return model.eval()


def embed_camera(model, camera):
    folder = Path("data/tracks") / camera
    vectors = {}
    for tid in np.load(folder / "embeddings.npz")["ids"]:
        crops = sorted((folder / f"{int(tid):03d}").glob("*.jpg"))
        picks = np.linspace(0, len(crops) - 1, min(20, len(crops))).astype(int)
        batch = torch.stack(
            [PREPARE(Image.open(crops[i]).convert("RGB")) for i in picks])
        with torch.inference_mode():
            out = torch.nn.functional.normalize(model(batch), dim=1)
        vectors[int(tid)] = torch.nn.functional.normalize(out.mean(0), dim=0)
    return vectors


def search(vectors, query_camera, query_id, camera):
    query = vectors[query_camera][query_id]
    scores = [(float(query @ v), t) for t, v in vectors[camera].items()]
    return sorted(scores, reverse=True)


def main():
    cases = [("G420", 11, "G339", 23), ("G339", 23, "G420", 11),
             ("G420", 11, "G299", None)]
    for name, path in [("ORIGINAL", "models/osnet_ain_safe.pt"),
                       ("FINE-TUNED", "models/osnet_ain_market_ft.pt")]:
        print(f"\n{name}: embedding tracks...", flush=True)
        model = load(path)
        vectors = {c: embed_camera(model, c) for c in ("G299", "G339", "G420")}
        for query_camera, query_id, camera, truth in cases:
            ranked = search(vectors, query_camera, query_id, camera)
            label = f"{query_camera} #{query_id} -> {camera}"
            if truth is None:
                print(f"{label}: no match expected, top score "
                      f"{ranked[0][0]:.3f}")
                continue
            rank = [t for _, t in ranked].index(truth) + 1
            score = ranked[rank - 1][0]
            other = max(s for s, t in ranked if t != truth)
            print(f"{label}: true match rank {rank}, score {score:.3f}, "
                  f"best wrong {other:.3f}, margin {score - other:+.3f}")


if __name__ == "__main__":
    main()
