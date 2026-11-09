"""Fetch pinned optional deployment sources. Does not install packages or start services."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def fetch(group, destination):
    dependencies = json.loads((ROOT / 'configs/deployment-dependencies.json').read_text())
    for name, spec in dependencies.items():
        if group != 'all' and group not in spec['groups']:
            continue
        checkout = destination / spec['directory']
        if checkout.exists():
            head = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
            dirty = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain'], text=True)
            if head != spec['commit'] or dirty:
                raise ValueError(f'Refusing to change existing checkout: {checkout}; expected clean {spec["commit"]}')
        else:
            checkout.mkdir(parents=True)
            subprocess.run(['git', 'init', str(checkout)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(['git', '-C', str(checkout), 'remote', 'add', 'origin', spec['repository']], check=True)
            subprocess.run(['git', '-C', str(checkout), 'fetch', '--depth', '1', 'origin', spec['commit']], check=True)
            subprocess.run(['git', '-C', str(checkout), 'checkout', '--detach', 'FETCH_HEAD'], check=True)
        print(f'{name}: {checkout} @ {spec["commit"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', choices=['pico', 'unitree', 'mcc', 'all'], required=True)
    parser.add_argument('--destination', type=Path, default=ROOT / 'external')
    args = parser.parse_args()
    fetch(args.component, args.destination.expanduser().resolve())
