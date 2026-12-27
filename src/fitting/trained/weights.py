"""Integrity checks for the data-only fitting weights shipped with this checkout."""

from hashlib import sha256
from pathlib import Path

from safetensors.torch import load

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "checkpoints/fitting"


def load_weights(root, name):
    """Check the same bytes we deserialize, before copying any parameters to a device."""
    root = Path(root)
    files = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split()
        files[relative] = digest
    if name not in files:
        raise ValueError(f"Missing checksum for {name}")
    data = (root / name).read_bytes()
    if sha256(data).hexdigest() != files[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return load(data)
