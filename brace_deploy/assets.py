"""Prepare standalone MuJoCo assets without editing the checked-in robot model."""
import hashlib
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from .runtime import ROOT


def standalone_model(path=None):
    source = Path(path or ROOT / 'assets/robots/g1/mjcf/g1_holo_compat.xml').expanduser()
    if not source.is_absolute() and not source.is_file():
        source = ROOT / 'assets/robots/g1' / source
    source = source.resolve()
    tree = ET.parse(source)
    root = tree.getroot()
    for sensors in root.findall('sensor'):
        root.remove(sensors)
    compiler = root.find('compiler')
    if compiler is not None:
        for key in ('meshdir', 'texturedir'):
            compiler.set(key, str((source.parent / compiler.get(key, '.')).resolve()))
    world = root.find('worldbody')
    if world is not None and not any(g.get('type') == 'plane' for g in world.findall('geom')):
        ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 0.05', rgba='0.7 0.7 0.7 1')
    content = ET.tostring(root, encoding='unicode')
    directory = Path(tempfile.gettempdir()) / 'brace-deployment-assets'
    directory.mkdir(exist_ok=True)
    destination = directory / (hashlib.sha256(content.encode()).hexdigest() + '.xml')
    if not destination.exists():
        with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        temporary.replace(destination)
    return destination


def validate_contract(meta, mjcf):
    """Require an exact G1 joint/body layout and finite actuator limits before driver creation."""
    import mujoco
    import numpy as np
    model=mujoco.MjModel.from_xml_path(str(standalone_model(mjcf)))
    joints=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(1,model.njnt)]
    bodies=[mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) for i in range(1,model.nbody)]
    if joints != meta['robot']['joint_names'] or bodies != meta['robot']['body_names'] or len(joints) != 29:
        raise ValueError('Checkpoint and deployment MJCF joint/body order differ')
    for key in ('stiffness','damping','effort_limits'):
        values=np.asarray(meta['control'].get(key),dtype=float)
        if values.shape != (29,) or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f'Missing or invalid checkpoint actuator {key}')
    if abs(float(meta['timing']['control_dt'])-0.02) > 1e-8:
        raise ValueError('G1 deployment transport requires the trained 50 Hz policy contract')
