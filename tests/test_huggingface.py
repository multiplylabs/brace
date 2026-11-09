"""Guard metadata-only sanitization and the exact public upload file set."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from brace_repro.huggingface import portable_config, reject_private_labels, validate
from brace_repro.runtime import sha256


def test_public_configs_preserve_model_and_wrench_settings_without_mutating_original():
    cfg = {'robot':NS(asset=NS(asset_root='/home/private/assets'), number_of_actions=29),
           'simulator':NS(experiment_name='historical_run'),
           'motion_lib':NS(motion_file='/tmp/private_motion.pt'),
           'agent':NS(model={'latent_dim':128}, teachers=[NS(name='exert',checkpoint='/tmp/exert.ckpt'),NS(name='comp',checkpoint='/tmp/comp.ckpt')]),
           'env':{'enable_torque':True, 'history_steps':25, 'scale':.1}}
    original = deepcopy(cfg)
    public = portable_config(cfg, 'student')
    assert cfg == original
    assert public['env'] == cfg['env'] and public['agent'].model == cfg['agent'].model
    assert public['robot'].number_of_actions == 29
    assert public['robot'].asset.asset_root == 'assets/robots/g1'
    assert public['simulator'].experiment_name == 'brace_student'
    assert [t.checkpoint for t in public['agent'].teachers] == ['artifacts/teachers/exert/last.ckpt','artifacts/teachers/comp/last.ckpt']


@pytest.mark.parametrize('text', ['/home/private/model.ckpt', '/tmp/ray/session/run', 'gs://private-bucket/model', 'recipe_'+'v'+str(6)+'teachers_run'])
def test_public_metadata_rejects_machine_paths_and_historical_model_labels(text):
    with pytest.raises(ValueError):
        reject_private_labels({'field':text})


def test_public_metadata_allows_architecture_description_and_paper_links():
    reject_private_labels('terrain/root/slope encoder; https://huggingface.co/papers/2610.07052')
    reject_private_labels('Source: https://github.com/multiplylabs/brace')


def test_upload_manifest_rejects_tampered_and_extra_files(tmp_path):
    payload=tmp_path/'model.safetensors'
    payload.write_bytes(b'checkpoint fixture')
    manifest={'files':[{'path':payload.name,'bytes':payload.stat().st_size,'sha256':sha256(payload)}]}
    (tmp_path/'artifact_manifest.json').write_text(json.dumps(manifest))
    validate(tmp_path)
    payload.write_bytes(b'tampered checkpoint')
    with pytest.raises(ValueError,match='checksum mismatch'):
        validate(tmp_path)
    payload.write_bytes(b'checkpoint fixture')
    (tmp_path/'unrelated.txt').write_text('not approved for publication')
    with pytest.raises(ValueError,match='Unexpected or missing'):
        validate(tmp_path)
