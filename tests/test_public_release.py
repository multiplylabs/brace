"""Verify the public fixture and the boundary around undistributed training data."""
import importlib.util
import json
from pathlib import Path

import pytest

from brace_repro.runtime import ROOT


def test_training_data_is_explicitly_external_and_not_a_runtime_download():
    public=json.loads((ROOT/'manifests/artifacts.json').read_text())
    external=json.loads((ROOT/'manifests/training-data.json').read_text())
    assert external['redistribution_rights_verified'] is False
    assert len(external['files']) == 1
    assert external['files'][0]['path'] not in {x['path'] for x in public['files']}
    assert all(x.get('url','').startswith('https://') for x in public['files'])


def test_procedural_fixture_is_a_finite_standing_reference_without_recorded_clips(tmp_path):
    torch=pytest.importorskip('torch')
    pytest.importorskip('mujoco')
    spec=importlib.util.spec_from_file_location('public_smoke',ROOT/'tools/generate_smoke_motion.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    output=module.generate(tmp_path/'smoke.pt',frames=4)
    data=torch.load(output,weights_only=False)
    assert data['gts'].shape==(4,33,3) and data['dps'].shape==(4,29)
    assert data['contacts'].sum().item()==8
    assert data['motion_files']==('procedural_standing.motion',)
    for key in ('gts','grs','gvs','gavs','dps','dvs'):
        assert torch.isfinite(data[key]).all()
        torch.testing.assert_close(data[key][0],data[key][-1])
    torch.testing.assert_close(torch.linalg.vector_norm(data['grs'],dim=-1),torch.ones(4,33))
    assert json.loads(output.with_suffix('.provenance.json').read_text())['recorded_motion_data_used'] is False
