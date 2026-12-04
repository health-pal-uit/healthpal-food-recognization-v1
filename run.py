"""Start the local review/demo API; one model instance per worker."""
import argparse
import os
import uvicorn
from healthpal_ai.releases import RELEASES

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", choices=RELEASES)
    parser.add_argument("--bundle", help="Path to the verified main10/main15 model bundle")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.release:
        os.environ["HEALTHPAL_RELEASE"] = args.release
    if args.bundle:
        os.environ["HEALTHPAL_MODEL_BUNDLE"] = args.bundle
    uvicorn.run("healthpal_ai.app:app", host="127.0.0.1", port=args.port, workers=1)
