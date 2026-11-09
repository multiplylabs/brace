"""Exercise XR coordinate conversion and GMR on synthetic body poses, without SDK initialization."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deployment/pico'))
import numpy as np
from xrobot_teleop_to_pose_zmq_server import _RetargetWorkerRuntime, XR_BODY_JOINT_NAMES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk',action='store_true',help='Also check compiled callback API; never calls xrt.init().')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/pico-validation.json')
    args=parser.parse_args()
    config={'actual_human_height':1.7,'gmr_max_iter':5,'send_human_motion':False,
            'min_link_height':0.0,'min_link_height_align_strategy':'startup_fixed',
            'min_link_height_bootstrap_frames':10}
    worker=_RetargetWorkerRuntime(config)
    # Unity coordinates: x across the shoulders, y up, z forward. Quaternions xyzw.
    points={'Pelvis':(0,.95,0),'Spine1':(0,1.1,0),'Spine2':(0,1.25,0),'Spine3':(0,1.4,0),
            'Neck':(0,1.5,0),'Head':(0,1.65,0)}
    for side,sign in [('Left',1),('Right',-1)]:
        points.update({f'{side}_Hip':(.1*sign,.9,0),f'{side}_Knee':(.1*sign,.5,0),
                       f'{side}_Ankle':(.1*sign,.1,0),f'{side}_Foot':(.1*sign,.05,.12),
                       f'{side}_Collar':(.12*sign,1.4,0),f'{side}_Shoulder':(.22*sign,1.4,0),
                       f'{side}_Elbow':(.42*sign,1.2,0),f'{side}_Wrist':(.5*sign,1.,0),
                       f'{side}_Hand':(.5*sign,.95,0)})
    poses=[[*points[name],0,0,0,1] for name in XR_BODY_JOINT_NAMES]
    human=worker._body_poses_to_pose_dict(poses)
    assert np.allclose(human['Pelvis'][0],[0,0,.95])
    for _ in range(10):
        qpos=worker.retarget.retarget(human,offset_to_ground=False)
        qpos=worker._apply_min_link_height_offset(qpos)
        assert qpos.shape==(36,) and np.isfinite(qpos).all()
    result={'hardware_opened':False,'synthetic_retarget_frames':10,'finite_qpos':True,
            'unity_to_robot_axes_checked':True,'callback_api_checked':False}
    if args.sdk:
        import xrobotoolkit_sdk as xrt
        for name in ('register_frame_callback','clear_frame_callback','has_frame_callback'):
            assert callable(getattr(xrt,name,None)),f'Missing SDK API: {name}'
        result['callback_api_checked']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(args.output.read_text())


if __name__=='__main__':
    main()
