"""Generate a static G1 execution fixture without reading recorded motion data."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def generate(output, frames=240):
    import mujoco
    import numpy as np
    import torch
    from brace_deploy.assets import standalone_model
    from brace_repro.runtime import atomic_json, sha256
    # Standing joint targets are part of the Apache-licensed robot config.
    sys.path.insert(0, str(ROOT/'vendor/ProtoMotions'))
    from protomotions.robot_configs.g1 import DEFAULT_JOINT_POS

    output = Path(output)
    if output.exists():
        raise ValueError(f'Refusing to replace motion library: {output}')
    if frames < 2:
        raise ValueError('At least two frames are required')
    model = mujoco.MjModel.from_xml_path(str(standalone_model()))
    data = mujoco.MjData(model)
    data.qpos[:3] = (0, 0, .8)
    data.qpos[3:7] = (1, 0, 0, 0)
    for jid in range(1, model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        for pattern, value in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pattern, name):
                data.qpos[model.jnt_qposadr[jid]] = value
    mujoco.mj_forward(model, data)
    feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, side+'_ankle_roll_link') for side in ('left','right')]
    heights = []
    for gid in range(model.ngeom):
        if model.geom_bodyid[gid] in feet and model.geom_contype[gid]:
            rotation = data.geom_xmat[gid].reshape(3,3)
            if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(rotation[2]) @ model.geom_size[gid]
            elif model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                extent = model.geom_size[gid,0] + abs(rotation[2,2])*model.geom_size[gid,1]
            else:
                raise ValueError('Unsupported foot collision geometry')
            heights.append(data.geom_xpos[gid,2]-extent)
    if not heights:
        raise ValueError('Expected G1 foot collision geometry')
    data.qpos[2] -= min(heights)
    mujoco.mj_forward(model, data)
    def repeated(value):
        return torch.as_tensor(np.array(value, copy=True), dtype=torch.float32).unsqueeze(0).repeat(frames,*([1]*np.ndim(value)))
    bodies, dofs = model.nbody-1, model.nv-6
    contact = torch.zeros(frames, bodies, dtype=torch.bool)
    contact[:, [fid-1 for fid in feet]] = True
    payload = {'gts':repeated(data.xpos[1:]), 'grs':repeated(data.xquat[1:,[1,2,3,0]]),
        'gvs':torch.zeros(frames,bodies,3), 'gavs':torch.zeros(frames,bodies,3),
        'dps':repeated(data.qpos[7:]), 'dvs':torch.zeros(frames,dofs), 'contacts':contact,
        'motion_lengths':torch.tensor([(frames-1)/50],dtype=torch.float32),
        'motion_dt':torch.tensor([.02],dtype=torch.float32),
        'motion_num_frames':torch.tensor([frames]), 'motion_weights':torch.ones(1),
        'length_starts':torch.tensor([0]), 'motion_files':('procedural_standing.motion',)}
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,output)
    atomic_json(output.with_suffix('.provenance.json'),{
        'kind':'procedural_execution_fixture', 'license':'Apache-2.0',
        'recorded_motion_data_used':False, 'frames':frames, 'fps':50,
        'generator':'tools/generate_smoke_motion.py', 'robot':'Unitree G1, 29 DoF',
        'robot_license':'assets/robots/g1/mesh/G1/LICENSE', 'sha256':sha256(output),
        'limitations':'Static standing only; not training data, a dataset subset, or a performance benchmark.'})
    print(f'Generated procedural standing fixture: {output}',flush=True)
    return output


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/motions/smoke.pt')
    args=parser.parse_args()
    generate(args.output)
