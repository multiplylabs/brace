"""Resolve the bundled deployment stack without a host-specific checkout."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def configure():
    for path in (ROOT, ROOT / 'vendor/ProtoMotions', ROOT / 'vendor/RoboJuDo'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.environ.setdefault('PM_ASSET_ROOT', str(ROOT / 'assets/robots/g1'))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
