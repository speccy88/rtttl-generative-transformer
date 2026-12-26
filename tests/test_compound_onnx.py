from pathlib import Path
import json
import subprocess
import sys
import pytest
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
ROOT=Path(__file__).resolve().parents[1]
def test_actual_numeric_graph_export_parity_entrypoint():
    r=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/verify_compound_onnx.py"),"--fixture-only"],capture_output=True,text=True,check=True)
    m=json.loads(r.stdout)
    assert m["fixture_only"] is True
    assert not m["browser_admitted"] and not m["release_eligible"]
    assert len(m["parity"]["cases"])==4
    assert m["parity"]["slide_cases"]==[{"offset":1,"events":8,"verified":True},{"offset":2,"events":8,"verified":True}]
    assert m["parity"]["causal_prefix_verified"] and m["parity"]["conditional_pitch_path_verified"]
    assert {r["events"] for r in m["parity"]["cases"]}=={1,3,5,8}
    assert all(r["outputs"]["duration_logits"]["shape"]==[r["batch"],r["events"],12] for r in m["parity"]["cases"])
