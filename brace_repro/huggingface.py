"""Prepare and publish the three BRACE checkpoints without changing research artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

from .runtime import ROOT, atomic_json, checkpoint_dir, profile, sha256

PAPER = '2610.07052'
REPO_ID = 'sudarshanharithas/BRACE'


def portable_config(config, stage):
    """Change location/run metadata only; preserve every numerical model setting."""
    import copy
    cfg = copy.deepcopy(config)
    cfg['robot'].asset.asset_root = 'assets/robots/g1'
    cfg['simulator'].experiment_name = f'brace_{stage}'
    cfg['motion_lib'].motion_file = profile()['training_motion']
    for teacher in getattr(cfg['agent'], 'teachers', ()):
        if teacher.name not in ('exert', 'comp'):
            raise ValueError(f'Unknown teacher: {teacher.name}')
        teacher.checkpoint = f'artifacts/teachers/{teacher.name}/last.ckpt'
    return cfg


def reject_private_labels(value):
    """Inspect metadata, rather than random tensor bytes, for historical labels/paths."""
    if isinstance(value, str):
        if re.search(r'(?i)(?:^|[_\W])v\d+(?:teachers)?(?=$|[_\W])|(?<![\w])/(?:home|root|tmp|mnt)/|gs://', value):
            raise ValueError('Public bundle contains a historical label or private location')
    elif isinstance(value, dict):
        for key, item in value.items():
            reject_private_labels(key)
            reject_private_labels(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_private_labels(item)


def prepare(output, repo_id=REPO_ID, *, onnx_dir, source_archive=None):
    import torch
    import yaml
    from safetensors.torch import load_file, save_file
    from protomotions.utils.hydra_replacement import get_class
    from .contracts import full_wrench_contract, teacher_observation_contract
    from .verify import materialize_normalizers, plain

    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    source_archive = Path(source_archive or ROOT/'release/brace-source.tar.gz').resolve()
    exported = Path(onnx_dir).resolve()
    if not source_archive.is_file() or not (exported/'unified_pipeline.onnx').is_file():
        raise ValueError('Prepare the audited source archive and validated student ONNX export first')
    output.mkdir(parents=True)
    source_hashes = {}
    summaries = {}
    for stage in ('exert', 'comp', 'student'):
        original = checkpoint_dir(stage)
        folder = output/Path(profile()['stages'][stage]['artifact_dir'])
        folder.mkdir(parents=True)
        weights = torch.load(original/'last.ckpt', map_location='cpu', weights_only=False)
        cfg = torch.load(original/'resolved_configs_inference.pt', map_location='cpu', weights_only=False)
        public_cfg = portable_config(cfg, stage)
        serialized = plain(public_cfg)
        reject_private_labels(serialized)
        # Architecture, action processing, and all observation/control/reward kernels stay identical.
        assert plain(cfg['agent'].model) == plain(public_cfg['agent'].model)
        assert plain(cfg['env']) == plain(public_cfg['env'])
        full_wrench_contract(stage, public_cfg['env'], public_cfg['agent'], inference=True)
        if stage != 'student':
            teacher_observation_contract(stage, public_cfg['agent'].model.actor.mu_model, public_cfg['env'], weights['model'])
        model = get_class(public_cfg['agent'].model._target_)(config=public_cfg['agent'].model)
        materialize_normalizers(model, weights['model'])
        model.load_state_dict(weights['model'], strict=True)
        if not all(torch.isfinite(value).all() for value in weights['model'].values()):
            raise ValueError(f'{stage}: nonfinite model tensor')
        shutil.copyfile(original/'last.ckpt', folder/'last.ckpt')
        source_hashes[stage] = sha256(original/'last.ckpt')
        assert sha256(folder/'last.ckpt') == source_hashes[stage]
        torch.save(public_cfg, folder/'resolved_configs_inference.pt')
        (folder/'resolved_configs_inference.yaml').write_text(yaml.safe_dump(serialized, sort_keys=False))
        safe_weights = {key: value.detach().cpu().contiguous().clone() for key, value in weights['model'].items()}
        save_file(safe_weights, folder/'model.safetensors', metadata={'format':'pt', 'paper':PAPER, 'stage':stage})
        restored = load_file(folder/'model.safetensors')
        assert set(restored) == set(safe_weights)
        assert all(torch.equal(restored[key], safe_weights[key]) for key in restored)
        shutil.copyfile(ROOT/'model_cards'/f'{stage}.md', folder/'README.md')
        summaries[stage] = {'checkpoint_state_preserved':True, 'safetensors_identical':True,
                            'strict_model_load':True, 'epoch':weights['epoch'], 'step_count':weights['step_count']}
    onnx_folder = output/'artifacts/student/compiled_models'
    onnx_folder.mkdir()
    shutil.copyfile(exported/'unified_pipeline.onnx', onnx_folder/'unified_pipeline.onnx')
    metadata = yaml.safe_load((exported/'unified_pipeline.yaml').read_text())
    metadata['metadata']['checkpoint'] = 'artifacts/student/last.ckpt'
    reject_private_labels(metadata)
    (onnx_folder/'unified_pipeline.yaml').write_text(yaml.safe_dump(metadata, sort_keys=False))
    for name in ('LICENSE', 'citation.bib', 'CITATION.cff'):
        shutil.copyfile(ROOT/name, output/name)
    (output/'source').mkdir()
    shutil.copyfile(source_archive, output/'source/brace-source.tar.gz')
    (output/'media').mkdir()
    shutil.copyfile(ROOT/'media/teaser.png', output/'media/teaser.png')
    card = (ROOT/'model_cards/README.md').read_text().replace('{{REPO_ID}}', repo_id)
    reject_private_labels(card)
    (output/'README.md').write_text(card)
    original_validation = json.loads((ROOT/'manifests/wrench-audit.json').read_text())
    atomic_json(output/'validation.json', {
        'tests_passed': original_validation['checks']['tests_passed'],
        'pipeline_cases_passed':original_validation['checks']['pipeline_cases_passed'],
        'checkpoint_checks': summaries,
        'full_retraining_completed':False, 'hardware_execution_validated':False,
        'source_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    })
    files = [{'path':str(p.relative_to(output)), 'bytes':p.stat().st_size, 'sha256':sha256(p)}
             for p in sorted(output.rglob('*')) if p.is_file()]
    atomic_json(output/'artifact_manifest.json', {'repository_id':repo_id, 'paper':PAPER,
        'model_license':'Apache-2.0', 'source_checkpoint_sha256':source_hashes, 'files':files})
    validate(output)
    return output


def validate(folder):
    folder = Path(folder).resolve()
    manifest = json.loads((folder/'artifact_manifest.json').read_text())
    expected = {entry['path'] for entry in manifest['files']}
    actual = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    if actual != expected | {'artifact_manifest.json'}:
        raise ValueError('Unexpected or missing files in model bundle')
    for entry in manifest['files']:
        path = folder/entry['path']
        if path.is_symlink() or not path.resolve().is_relative_to(folder):
            raise ValueError('Model bundle path escapes its directory')
        if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Bundle checksum mismatch: {entry["path"]}')
        reject_private_labels(entry['path'])
        if path.suffix in ('.md', '.json', '.yaml', '.cff', '.bib'):
            reject_private_labels(path.read_text())
    print(f'Validated {len(actual)} public model files', flush=True)
    return manifest


def publish(folder):
    """Stage privately, publish atomically, then check every file without credentials."""
    from huggingface_hub import HfApi, hf_hub_url, get_token
    if not get_token():
        raise ValueError('Hugging Face login required; run hf auth login')
    folder = Path(folder).resolve()
    manifest = validate(folder)
    api = HfApi()
    api.whoami()
    repo_id = manifest['repository_id']
    # A pre-existing repository must be handled deliberately rather than overwritten.
    api.create_repo(repo_id=repo_id, repo_type='model', private=True, exist_ok=False)
    result = api.upload_folder(repo_id=repo_id, folder_path=folder, repo_type='model',
        allow_patterns=[entry['path'] for entry in manifest['files']]+['artifact_manifest.json'],
        commit_message='Release BRACE student and rich-observation wrench teachers')
    revision = result.oid
    api.update_repo_settings(repo_id=repo_id, repo_type='model', private=False, gated=False)
    remote = api.model_info(repo_id, revision=revision, token=False)
    if remote.private or remote.gated:
        raise ValueError('Model release is not publicly downloadable')
    expected = manifest['files'] + [{'path':'artifact_manifest.json', 'bytes':(folder/'artifact_manifest.json').stat().st_size,
                                   'sha256':sha256(folder/'artifact_manifest.json')}]
    for entry in expected:
        url = hf_hub_url(repo_id=repo_id, filename=entry['path'], revision=revision)
        import hashlib
        digest, size = hashlib.sha256(), 0
        with urllib.request.urlopen(url, timeout=120) as response:
            for block in iter(lambda:response.read(8*1024*1024), b''):
                digest.update(block)
                size += len(block)
        if size != entry['bytes'] or digest.hexdigest() != entry['sha256']:
            raise ValueError(f'Public download verification failed: {entry["path"]}')
        print(f'Public download verified: {entry["path"]}', flush=True)
    report = {'repo_id':repo_id, 'url':f'https://huggingface.co/{repo_id}', 'revision':revision,
              'private':False, 'gated':False, 'anonymous_files_verified':len(expected),
              'paper':PAPER, 'checkpoint_state_preserved':True, 'safetensors_identical':True}
    atomic_json(ROOT/'runs/huggingface-release.json', report)
    print(json.dumps(report,indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--output', type=Path, required=True)
    prepare_parser.add_argument('--repo-id', default=REPO_ID)
    prepare_parser.add_argument('--onnx-dir', type=Path, required=True)
    prepare_parser.add_argument('--source-archive', type=Path)
    for command in ('validate', 'publish'):
        item = sub.add_parser(command)
        item.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        from brace_deploy.runtime import configure
        configure()
        prepare(args.output, args.repo_id, onnx_dir=args.onnx_dir, source_archive=args.source_archive)
    elif args.command == 'validate':
        validate(args.bundle)
    else:
        publish(args.bundle)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
