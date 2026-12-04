"""Verify the frozen weights and policy settings without running inference."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from healthpal_ai.model_bundle import checkpoint_path
from healthpal_ai.releases import RELEASES, load_release, verify_loader_artifacts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=RELEASES)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    profile, manifest, _ = load_release(args.release)
    verify_loader_artifacts(manifest)
    with checkpoint_path(manifest, args.bundle):
        print("Verified:", profile, manifest["model_version"], manifest["sha256"])
