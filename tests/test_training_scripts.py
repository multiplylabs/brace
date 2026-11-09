import json
from pathlib import Path
import subprocess
from brace_repro.runtime import ROOT


def test_public_scripts_launch_the_correct_guarded_stage():
    recipes={'train_exert_teacher.sh':'teacher_exert_richobs.py','train_comp_teacher.sh':'teacher_comp_richobs.py','distill_student.sh':'student_dual_flow.py'}
    for script,recipe in recipes.items():
        result=subprocess.run([str(ROOT/'scripts'/script),'--run','script-check','--max-steps','65536','--dry-run'],cwd='/tmp',capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        assert recipe in result.stdout
        assert 'anyscale' not in result.stdout.lower()
