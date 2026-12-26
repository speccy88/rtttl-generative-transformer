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

def test_measured_usable_memory_identity_not_physical_threshold(monkeypatch):
    from types import SimpleNamespace
    from rtttl_gen import native_fp16_smoke as m
    props=SimpleNamespace(total_memory=8164212736,uuid="12345678-1234-1234-1234-123456789abc")
    monkeypatch.setattr(m.torch.cuda,"mem_get_info",lambda:(8065843200,8164212736))
    monkeypatch.setattr(m.torch.cuda,"get_device_properties",lambda gpu:props)
    def smi(*a,**kw):
        assert a[0][0]=="/usr/bin/nvidia-smi" and kw["timeout"]==1
        return "GPU-12345678-1234-1234-1234-123456789abc,7.5,8192,94,7693"
    monkeypatch.setattr(m.subprocess,"check_output",smi)
    identity,free=m.cuda_memory_identity("cuda:0")
    assert free==8065843200 and identity["cuda_total_bytes"]==identity["device_properties_total_memory_bytes"]==8164212736
    assert identity["cuda_total_bytes"]<8*1024**3-256*1024**2 and identity["uuid_match"] is True
    props.uuid=None
    assert m.cuda_memory_identity("cuda:0")[0]["uuid_match"] is None
    props.uuid="02345678-1234-1234-1234-123456789abc"
    with pytest.raises(RuntimeError,match="physical identity"):m.cuda_memory_identity("cuda:0")
    props.uuid="12345678-1234-1234-1234-123456789abc"
    props.total_memory+=1
    with pytest.raises(RuntimeError,match="free-memory"):m.cuda_memory_identity("cuda:0")
    props.total_memory=8164212736
    monkeypatch.setattr(m.torch.cuda,"mem_get_info",lambda:(6*1024**3-1,8164212736))
    with pytest.raises(RuntimeError,match="free-memory"):m.cuda_memory_identity("cuda:0")
    monkeypatch.setattr(m.torch.cuda,"mem_get_info",lambda:(8164212737,8164212736))
    with pytest.raises(RuntimeError,match="free-memory"):m.cuda_memory_identity("cuda:0")
    monkeypatch.setattr(m.torch.cuda,"mem_get_info",lambda:(8065843200,8164212736))
    for raw in ("GPU-12345678-1234-1234-1234-123456789abc,7.5,7800,94,7693","GPU-12345678-1234-1234-1234-123456789abc,7.5,8192,1025,7693","GPU-12345678-1234-1234-1234-123456789abc,7.5,8192,94,6143","GPU-12345678-1234-1234-1234-123456789abc,8.0,8192,94,7693","GPU-12345678-1234-1234-1234-123456789abc,7.5,8192,94,7693\nother"):
        monkeypatch.setattr(m.subprocess,"check_output",lambda *a,**k:raw)
        with pytest.raises(RuntimeError,match="physical identity"):m.cuda_memory_identity("cuda:0")
