import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/plan_development_native_variance.py"
spec=importlib.util.spec_from_file_location("plan_development",SCRIPT)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_isolated_actual_plan_and_closed_execution():
    cmd=[sys.executable,"-I","-B",str(SCRIPT)]
    p=json.loads(subprocess.check_output(cmd+["--plan"],text=True))
    assert (p["families"],p["events"],p["endings"],p["windows"])==(19,1850,19,24)
    assert set(p["validation_members"])=={"checksums.json","manifest.jsonl","stats.json","val.jsonl"}
    assert not any(p[k] for k in ("actual_execution","approved_execution","per_family_output","generation","release_authorized"))
    assert p["arms"]["D"]["best_step"]==232 and p["model_order"]==["A","D"]
    for args in ([],["--execute"],["--plan","--execute"]):
        r=subprocess.run(cmd+args,capture_output=True,text=True)
        assert r.returncode==2 and not r.stderr and json.loads(r.stdout)==dict(status="withheld",reason="execution-disabled",actual_execution=False)

def test_only_exact_source_files_read(monkeypatch,tmp_path):
    original=Path.open
    seen=[]
    def spy(self,*args,**kwargs):
        seen.append(str(self.relative_to(ROOT)))
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,"open",spy)
    p=m.plan()
    assert seen==list(p["source_pins"])
    assert m.APPROVED_EXECUTION is False
