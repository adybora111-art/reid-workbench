from pathlib import Path

from reid.embedder import PersonEmbedder

embedder = PersonEmbedder()
vectors = {}
for name in ["person1_front", "person1_back", "person2"]:
    path = next(Path("data").glob(f"{name}.*"), None)
    if path is None:
        raise SystemExit(f"Missing photo: {name}")
    crop = embedder.crop_person(path)
    crop.save(f"data/crop_{name}.jpg")
    vectors[name] = embedder.embed(crop)

same = float(vectors["person1_front"] @ vectors["person1_back"])
diff_front = float(vectors["person1_front"] @ vectors["person2"])
diff_back = float(vectors["person1_back"] @ vectors["person2"])
print(f"Same person (front vs back):   {same:.3f}")
print(f"Different (front vs person2):  {diff_front:.3f}")
print(f"Different (back vs person2):   {diff_back:.3f}")