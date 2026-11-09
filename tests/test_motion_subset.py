from pathlib import Path
import pytest

torch = pytest.importorskip('torch')
from brace_repro.motions import subset,FRAME_KEYS,MOTION_KEYS


def test_subset_preserves_contacts_and_rebuilds_indices(tmp_path):
    data={key:torch.arange(15).reshape(5,3).clone() for key in FRAME_KEYS}
    data.update({'length_starts':torch.tensor([0,2]),'motion_num_frames':torch.tensor([2,3]),'motion_lengths':torch.tensor([0.02,0.04]),'motion_dt':torch.tensor([0.02,0.02]),'motion_weights':torch.ones(2),'motion_files':('/old/root/a.motion','/old/root/b.motion')})
    source=tmp_path/'source.pt'; out=tmp_path/'subset.pt'; torch.save(data,source)
    subset(source,out,[1])
    actual=torch.load(out,weights_only=False)
    assert actual['length_starts'].tolist()==[0]
    assert actual['motion_num_frames'].tolist()==[3]
    assert torch.equal(actual['contacts'],data['contacts'][2:5])
    assert actual['motion_files']==('b.motion',)
    assert out.stat().st_size<10000


def test_deploy_format_is_rejected_before_rollout(tmp_path):
    source=tmp_path/'deploy.pt'; torch.save({'dof_pos':torch.zeros(5,29)},source)
    with pytest.raises(ValueError,match='packed library'):
        subset(source,tmp_path/'bad.pt',[0])
