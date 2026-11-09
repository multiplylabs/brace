"""Run finite reproduction checks, optionally including all three GPU training stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brace_repro.runtime import atomic_json, profile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,help='Unique name for this verification run')
    parser.add_argument('--gpu',action='store_true',help='Also run IsaacLab inference and one training epoch per stage')
    args=parser.parse_args()
    if Path(args.run).name!=args.run or args.run in ('.','..'):
        parser.error('--run must be one directory name')
    root=ROOT/'runs'/args.run
    if root.exists():
        parser.error('Output already exists; choose a new --run')
    cases=[['doctor','--deep'],['sim2sim','--steps','100','--output',str(root/'mujoco-zero')],['sim2sim','--mode','exert','--force','3','0','0','--steps','100','--output',str(root/'mujoco-exert')],['sim2sim','--mode','comp','--force','6','0','0','--steps','100','--output',str(root/'mujoco-comp')],['export','--output',str(root/'export')],['sim2sim','--onnx',str(root/'export/unified_pipeline.onnx'),'--steps','100','--output',str(root/'mujoco-onnx')],['evaluate','--simulator','mujoco','--mode','exert','--force','3','0','0','--override','agent.evaluator.max_eval_steps=100','--output',str(root/'perclip')]]
    # Pure moments catch force-only fallbacks; combined loads exercise the shared
    # actuator cone. Check both teachers and both student modes, including ONNX.
    for stage, mode in (('exert','exert'), ('comp','comp'), ('student','exert'), ('student','comp')):
        for combined in (False, True):
            case = ['sim2sim','--stage',stage,'--mode',mode,'--torque','.1','.2','-.1',
                    '--steps','100','--output',str(root/f'wrench-{stage}-{mode}-{"combined" if combined else "torque"}')]
            if combined:
                case += ['--force','3','1','-.5']
            if stage == 'student':
                case += ['--onnx',str(root/'export/unified_pipeline.onnx')]
            cases.append(case)
    if args.gpu:
        cases.append(['infer','--steps','50','--output',str(root/'isaac')])
        for stage in ('exert','comp','student'):
            training=['train','--stage',stage,'--run',args.run+'-'+stage,'--num-envs','2','--batch-size','32','--max-steps','64','--motion',profile()['smoke_motion'],'--override','agent.evaluator.eval_metrics_every=None']
            if stage == 'student':
                # Exercise the full chain with the teachers just trained above.
                training += ['--teacher-exert',str(ROOT/'runs'/(args.run+'-exert')/'last.ckpt'),
                             '--teacher-comp',str(ROOT/'runs'/(args.run+'-comp')/'last.ckpt')]
            cases.append(training)
    records=[]
    for case in cases:
        cmd=[sys.executable,'-m','brace_repro',*case]
        code=subprocess.run(cmd,cwd=ROOT).returncode
        if code == 0 and case[0] == 'sim2sim' and '--torque' in case:
            metrics = json.loads((Path(case[case.index('--output')+1])/'metrics.json').read_text())['mean_metrics']
            mode = case[case.index('--mode')+1]
            torque_key = 'hand_force/torque_cmd_norm' if mode == 'exert' else 'hand_disturbance/torque_ext_w_norm'
            if metrics.get(torque_key, 0) <= 0:
                raise RuntimeError(f'Nonzero moment command was not exercised: {case}')
            if case[case.index('--stage')+1] == 'student':
                published = metrics.get('task_mode/torque_cmd_eff_norm', 0)
                if (mode == 'exert' and published <= 0) or (mode == 'comp' and published != 0):
                    raise RuntimeError(f'Incorrect student moment command for {mode}: {published}')
        records.append({'command':case,'exit_code':code})
        atomic_json(root/'validation.json',{'kind':'functional_pipeline_check','cases':records,'paper_performance_reproduced':False})
        if code:
            return code
    return 0


if __name__=='__main__':
    raise SystemExit(main())
