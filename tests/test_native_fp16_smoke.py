"""No CUDA or actual training required; numeric CPU reference only."""
import json,subprocess,sys
from pathlib import Path
import pytest
import torch
from rtttl_gen.native_fp16_smoke import fixture,cpu_reference,run_native_fp16
ROOT=Path(__file__).resolve().parents[1]
def test_numeric_fp32_reference_deterministic_not_native_fallback():
    torch.set_num_threads(1)
    a,b=fixture();x,g=cpu_reference(a,b)
    c,d=fixture();y,h=cpu_reference(c,d)
    assert x==y and x>0
    assert g.keys()==h.keys()
    for k in g:torch.testing.assert_close(g[k],h[k],rtol=0,atol=0)
    if torch.__version__!="2.13.0+cu126" or not torch.cuda.is_available():
        with pytest.raises(RuntimeError):run_native_fp16(source_commit="a"*40,source_tree="b"*40)
def test_actual_plan_refuses_implicit_device_selection():
    r=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/verify_native_fp16.py"),"--plan"],capture_output=True,text=True,check=True)
    x=json.loads(r.stdout)
    assert x["actual_dispatch"] is False and x["cuda_required"] is True and x["external_watchdog_required"] is True
