import hashlib
from pathlib import Path

import torch

EXPECTED = "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f"

source = next(Path("models").glob("osnet_ain_x1_0_msmt17*.pth"))
actual = hashlib.sha256(source.read_bytes()).hexdigest()
if actual != EXPECTED:
    raise SystemExit(f"Fingerprint mismatch, not loading. Got {actual}")
print("Fingerprint matches")

# Unsafe mode is used only here, after the file has been checked
checkpoint = torch.load(source, map_location="cpu", weights_only=False)
state = checkpoint.get("state_dict", checkpoint)
torch.save(dict(state), "models/osnet_ain_safe.pt")
print("Saved models/osnet_ain_safe.pt")