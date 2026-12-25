import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from reid.embedder import PersonEmbedder

BATCH = 32


def parse(path):
    # 0002_c1s1_000451_03.jpg -> person 2, camera 1
    person, rest = path.name.split("_", 1)
    return int(person), int(rest[1])


def average_precision(matches):
    hits = np.flatnonzero(matches)
    return (np.arange(1, len(hits) + 1) / (hits + 1)).mean()


def extract(embedder, files, label):
    vectors, start = [], time.perf_counter()
    for i in range(0, len(files), BATCH):
        batch = torch.stack([
            embedder.prepare(Image.open(f).convert("RGB"))
            for f in files[i:i + BATCH]
        ])
        with torch.inference_mode():
            out = embedder.model(batch)
        vectors.append(torch.nn.functional.normalize(out, dim=1).numpy())
        if (i // BATCH) % 20 == 0:
            print(f"{label}: {i}/{len(files)} "
                  f"({time.perf_counter() - start:.0f} s)")
    return np.concatenate(vectors)


# Check the metric on a known example: hits at ranks 1 and 3
assert abs(average_precision(np.array([True, False, True])) - 5 / 6) < 1e-9

query_dir = next(Path("data/market1501").rglob("query"))
queries = sorted(query_dir.glob("*.jpg"))
gallery = sorted((query_dir.parent / "bounding_box_test").glob("*.jpg"))
print(f"Queries: {len(queries)}  Gallery: {len(gallery)}")

embedder = PersonEmbedder()
q_vectors = extract(embedder, queries, "query")
g_vectors = extract(embedder, gallery, "gallery")
g_person, g_camera = map(np.array, zip(*map(parse, gallery)))

first_hits, precisions = [], []
for vector, path in zip(q_vectors, queries):
    person, camera = parse(path)
    order = np.argsort(-(g_vectors @ vector))
    # Skip junk images and this person's shots from the same camera
    junk = (g_person[order] == -1) | (
        (g_person[order] == person) & (g_camera[order] == camera))
    matches = g_person[order][~junk] == person
    if matches.any():
        first_hits.append(np.argmax(matches))
        precisions.append(average_precision(matches))

first_hits = np.array(first_hits)
print(f"Evaluated queries: {len(first_hits)}")
for k in (1, 5, 10):
    print(f"Rank-{k}: {100 * np.mean(first_hits < k):.1f}%")
print(f"mAP: {100 * np.mean(precisions):.1f}%")