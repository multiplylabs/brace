"""Download only published artifact URLs and verify bytes before installing them."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def download(entry):
    target = (ROOT / entry['path']).resolve()
    if not target.is_relative_to(ROOT / 'data') and not target.is_relative_to(ROOT / 'artifacts'):
        raise ValueError(f"Artifact destination must be under data/ or artifacts/: {entry['path']}")
    url = entry.get('url')
    if not url or not url.startswith('https://'):
        raise ValueError(f"No public URL for {entry['path']}; see docs/artifacts.md")
    if target.exists():
        with target.open('rb') as existing:
            digest = hashlib.file_digest(existing, 'sha256').hexdigest()
        if digest == entry['sha256'] and target.stat().st_size == entry['bytes']:
            print(f"Verified existing {entry['path']}")
            return
        raise ValueError(f"Refusing to replace mismatched existing artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix+'.download')
    try:
        digest, count = hashlib.sha256(), 0
        with urllib.request.urlopen(url, timeout=30) as response, temp.open('wb') as stream:
            for block in iter(lambda: response.read(8*1024*1024), b''):
                digest.update(block); count += len(block); stream.write(block)
        if count != entry['bytes'] or digest.hexdigest() != entry['sha256']:
            raise ValueError(f"Artifact checksum/size mismatch: {entry['path']}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Downloaded and verified {entry['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-training-motion', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'manifests/artifacts.json').read_text())
    if args.include_training_motion:
        external = json.loads((ROOT/'manifests/training-data.json').read_text())
        manifest['files'] += external['files']
    for entry in manifest['files']:
        if 'g1_bones_locomotion_lower_body_upper_locomanip.pt' in entry['path'] and not args.include_training_motion:
            continue
        download(entry)


if __name__=='__main__':
    main()
