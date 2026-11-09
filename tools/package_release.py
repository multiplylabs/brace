"""Build a source-only archive from the audited Git file set."""
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from brace_repro.release import audit, source_files
from brace_repro.runtime import atomic_json

files = sorted(set(source_files()) | {"manifests/release-files.json"})
atomic_json(ROOT / "manifests/release-files.json", {"files": files})

if audit():
    raise SystemExit(1)
destination=ROOT/'release/brace-source.tar.gz'
destination.parent.mkdir(exist_ok=True)
with tarfile.open(destination,'w:gz') as archive:
    for item in files:
        path=Path(item)
        archive.add(ROOT/path,arcname=str(Path('brace')/path),recursive=False)
print(destination)
