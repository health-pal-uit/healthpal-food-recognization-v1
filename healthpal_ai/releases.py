"""Named, checksum-verified releases. The default remains the measured main10 release."""
from pathlib import Path
import hashlib
import importlib
import importlib.util
import json
import os

ROOT = Path(__file__).resolve().parents[1]
RELEASES = {
    "main10": ("models/model-manifest.json", "config/policy-v1.json"),
    "protected95-preview": ("models/protected95-manifest.json", "config/protected95-policy-preview.json"),
    "main15-preview": ("models/main15-manifest.json", "config/main15-policy-preview.json"),
}
LOADER_MODULES = {
    "healthpal_protected_head",
    "healthpal_mc_head",
    "healthpal_mc_expanded",
    "healthpal_mc_precision",
    "healthpal_corn_head",
    "healthpal_corn_region",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def release_paths(profile=None):
    profile = profile if profile is not None else os.environ.get("HEALTHPAL_RELEASE", "main10")
    if profile not in RELEASES:
        raise RuntimeError(f"Unknown HEALTHPAL_RELEASE; choose from {', '.join(RELEASES)}")
    manifest, policy = RELEASES[profile]
    return profile, ROOT / manifest, ROOT / policy


def load_release(profile=None):
    profile, manifest_path, policy_path = release_paths(profile)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads(policy_path.read_text(encoding="utf-8"))
    if digest(policy_path) != manifest["policy_config_sha256"]:
        raise RuntimeError("Frozen policy configuration checksum mismatch")
    names = manifest["names"]
    if len(names) != manifest["native_output_count"]:
        raise RuntimeError("Manifest output count differs from its class names")
    ids = config["target_class_ids"]
    if (len(set(ids)) != len(ids) or any(not isinstance(cid, int) or cid < 0 or cid >= len(names) for cid in ids)
            or [names[cid] for cid in ids] != config["target_labels"]):
        raise RuntimeError("Policy catalogue differs from the model manifest")
    return profile, manifest, config


def verify_loader_artifacts(manifest):
    for record in manifest.get("loader_modules", []):
        if record["module"] not in LOADER_MODULES or record["local_file"] != record["module"] + ".py":
            raise RuntimeError("Unsupported checkpoint loader module")
        path = (ROOT / record["local_file"]).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file() or digest(path) != record["sha256"]:
            raise RuntimeError("Checkpoint loader missing or checksum mismatch")


def load_checkpoint_modules(manifest):
    verify_loader_artifacts(manifest)
    for record in manifest.get("loader_modules", []):
        path = (ROOT / record["local_file"]).resolve()
        spec = importlib.util.find_spec(record["module"])
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != path:
            raise RuntimeError("Checkpoint loader is shadowed by another module")
        module = importlib.import_module(record["module"])
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("Checkpoint loader path differs from manifest")
