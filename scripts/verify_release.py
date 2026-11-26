"""Verify the frozen weights and policy settings without running inference."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from healthpal_ai.releases import RELEASES, load_release, verify_loader_artifacts
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--release',choices=list(RELEASES));args=parser.parse_args()
    profile,manifest,_=load_release(args.release)
    path=ROOT/manifest['local_file']
    assert path.is_file(),'Download the selected artifact and run scripts/import_model.py --source <path>.'
    assert digest(path)==manifest['sha256'],'Checkpoint checksum mismatch.'
    verify_loader_artifacts(manifest)
    print('Verified:',profile,manifest['model_version'],manifest['sha256'])
