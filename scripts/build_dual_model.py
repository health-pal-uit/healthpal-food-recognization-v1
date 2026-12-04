"""Pack the frozen main10 and main15 checkpoints into one verified .pt."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from healthpal_ai.model_bundle import BUNDLE_MANIFEST, BUNDLED_RELEASES, FORMAT
from healthpal_ai.releases import digest, load_release, verify_loader_artifacts


def build(sources):
    metadata = {"format": FORMAT, "members": {}}
    checkpoints = {}
    for profile in BUNDLED_RELEASES:
        _, manifest, _ = load_release(profile)
        verify_loader_artifacts(manifest)
        data = bytearray(sources[profile].read_bytes())
        if len(data) != manifest["bytes"] or hashlib.sha256(data).hexdigest() != manifest["sha256"]:
            raise RuntimeError(f"{profile} source differs from its frozen checkpoint")
        checkpoints[profile] = torch.frombuffer(data, dtype=torch.uint8)
        metadata["members"][profile] = {key: manifest[key] for key in ("model_version", "sha256", "bytes")}

    target = ROOT / "models/healthpal-main10-main15-v1.pt"
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            torch.save({"format": FORMAT, "checkpoints": checkpoints}, stream)
        metadata.update(sha256=digest(temp), bytes=temp.stat().st_size)
        if BUNDLE_MANIFEST.exists() and json.loads(BUNDLE_MANIFEST.read_text(encoding="utf-8")) != metadata:
            raise RuntimeError("Rebuilt artifact differs from the frozen bundle manifest")
        if target.exists():
            if target.stat().st_size != metadata["bytes"] or digest(target) != metadata["sha256"]:
                raise RuntimeError("A different bundle already exists at the output path")
        else:
            temp.replace(target)
        if not BUNDLE_MANIFEST.exists():
            BUNDLE_MANIFEST.write_bytes((json.dumps(metadata, indent=2) + "\n").encode("utf-8"))
    finally:
        temp.unlink(missing_ok=True)
    print(f"Verified {target.name} ({metadata['bytes']:,} bytes, SHA-256 {metadata['sha256']})")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main10", type=Path, default=ROOT / "models/healthpal-selected-92.pt")
    parser.add_argument("--main15", type=Path, required=True, help="Repaired corn 95-output checkpoint")
    args = parser.parse_args()
    build({"main10": args.main10, "main15-preview": args.main15})
