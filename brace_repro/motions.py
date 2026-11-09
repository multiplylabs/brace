"""Extract a deterministic, contact-labelled smoke library from the packed training set."""
from __future__ import annotations

from pathlib import Path
from .runtime import atomic_json, sha256

FRAME_KEYS = ("gts", "grs", "gvs", "gavs", "dvs", "dps", "contacts")
MOTION_KEYS = ("motion_lengths", "motion_dt", "motion_num_frames", "motion_weights")


def subset(source, output, ids=(0, 1, 2, 3)):
    import torch
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError(f"Refusing to replace motion library: {output}")
    data = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    needed = set(FRAME_KEYS + MOTION_KEYS + ("length_starts", "motion_files"))
    missing = needed - data.keys()
    if missing:
        raise ValueError(f"Expected a ProtoMotions packed library with contact labels; missing {sorted(missing)}")
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(data['motion_num_frames']):
        raise ValueError("Motion IDs must be unique and within the source library")
    frames = {key: [] for key in FRAME_KEYS}
    starts, cursor = [], 0
    for idx in ids:
        start, count = int(data["length_starts"][idx]), int(data["motion_num_frames"][idx])
        for key in frames:
            frames[key].append(data[key][start:start + count])
        starts.append(cursor)
        cursor += count
    result = {key: torch.cat(value).clone() for key, value in frames.items()}
    indices = torch.tensor(ids, dtype=torch.long)
    result.update({key: data[key][indices].clone() for key in MOTION_KEYS})
    result['length_starts'] = torch.tensor(starts, dtype=data['length_starts'].dtype)
    result['motion_files'] = tuple(Path(data['motion_files'][i]).name for i in ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    atomic_json(output.with_suffix('.ids.json'), {'source_filename': source.name, 'original_motion_ids': list(ids), 'motion_names': list(result['motion_files']), 'sha256': sha256(output), 'purpose': 'functional smoke; training subset, not a held-out benchmark'})
    return output
