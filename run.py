"""Start the local review/demo API; one model instance per worker."""
import argparse
import os
import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", choices=["main10", "protected95-preview"])
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.release:
        os.environ["HEALTHPAL_RELEASE"] = args.release
    uvicorn.run("healthpal_ai.app:app", host="127.0.0.1", port=args.port, workers=1)
