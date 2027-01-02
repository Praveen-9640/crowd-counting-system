"""Pin the three stock checkpoints supported by Flowline. Never replace local files."""

import os
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "models"
SHA256 = {
    "yolo11n": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11s": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "yolov8n": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
}


def verify(path, name):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256[name]:
            raise ValueError(
                f"{name}.pt failed SHA-256 verification. Restore the official weights."
            )


def checkpoint(name, download=False):
    if name not in SHA256:
        raise ValueError("Unsupported checkpoint")
    target = ROOT / f"{name}.pt"
    if not target.is_file():
        if not download:
            raise FileNotFoundError(
                f"{target.name} missing. Rebuild the image with bundled weights."
            )
        ROOT.mkdir(exist_ok=True)
        url = f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{target.name}"
        with NamedTemporaryFile(dir=ROOT, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urlopen(url, timeout=30) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            verify(tmp, name)
            tmp.chmod(0o644)
            os.link(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    verify(target, name)
    return target


if __name__ == "__main__":
    import sys

    for model in SHA256:
        print(checkpoint(model, download="--fetch" in sys.argv))
