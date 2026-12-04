"""Load the selected source checkpoint from the verified dual-mode artifact."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .releases import ROOT, digest


FORMAT = "healthpal-dual-checkpoint-v1"
BUNDLE_MANIFEST = ROOT / "models/dual-mode-bundle.json"
BUNDLED_RELEASES = ("main10", "main15-preview")


@contextmanager
def checkpoint_path(manifest, bundle=None):
    bundle = bundle if bundle is not None else os.environ.get("HEALTHPAL_MODEL_BUNDLE")
    if not bundle:
        path = Path(os.environ.get("HEALTHPAL_MODEL_PATH", ROOT / manifest["local_file"]))
        if not path.is_file() or digest(path) != manifest["sha256"]:
            raise RuntimeError("Selected checkpoint missing or checksum mismatch")
        yield path
        return

    index = json.loads(BUNDLE_MANIFEST.read_text(encoding="utf-8"))
    if index["format"] != FORMAT or set(index["members"]) != set(BUNDLED_RELEASES):
        raise RuntimeError("Unsupported model bundle manifest")
    matches = [profile for profile, member in index["members"].items()
               if member["model_version"] == manifest["model_version"] and member["sha256"] == manifest["sha256"]]
    if len(matches) != 1:
        raise RuntimeError("Selected release is unavailable in the dual-mode bundle")
    profile = matches[0]
    archive = Path(bundle)
    if not archive.is_file() or archive.stat().st_size != index["bytes"] or digest(archive) != index["sha256"]:
        raise RuntimeError("Model bundle missing or checksum mismatch")

    import torch

    package = torch.load(archive, map_location="cpu", weights_only=True)
    if package.get("format") != FORMAT or set(package.get("checkpoints", {})) != set(BUNDLED_RELEASES):
        raise RuntimeError("Unexpected model bundle contents")
    stored = package["checkpoints"][profile]
    if (not isinstance(stored, torch.Tensor) or stored.dtype != torch.uint8 or stored.ndim != 1
            or not stored.is_contiguous() or stored.numel() != manifest["bytes"]):
        raise RuntimeError("Invalid bundled checkpoint data")
    data = memoryview(stored.numpy())
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise RuntimeError("Bundled checkpoint checksum mismatch")
    with TemporaryDirectory(prefix="healthpal-checkpoint-") as temporary:
        path = Path(temporary) / Path(manifest["local_file"]).name
        path.write_bytes(data)
        del package, stored, data
        yield path
