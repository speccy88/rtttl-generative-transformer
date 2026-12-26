"""Exact source-only A admission and scalar protocol tests; no real artifacts."""
import importlib.util,json,subprocess,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
script=ROOT/'scripts/evaluate_standard_v1_a.py'
spec=importlib.util.spec_from_file_location('v1_a',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_exact_common_source_and_v1_pins():
    common=m.owned_source(ROOT/'scripts/evaluate_standard_matched.py')
    assert common.PROTOCOL_SHA256=='d16cc722c2820bbe50522b819f2ff14773df5f83c0dc7bb985542860be79a653'
    assert set(m.ARTIFACTS)=={'model.safetensors','tokenizer.json','config.json'}
    assert m.CONFIG==json.loads((ROOT/'configs/v1_release_job_2m.json').read_text())['model']
    assert m.NATIVE_CUDA_APPROVED is False

def test_isolated_plans_and_native_refusal():
    cmd=[sys.executable,'-I','-B',str(script)]
    for dev in ('cpu','cuda'):
        p=json.loads(subprocess.check_output(cmd+['--device',dev,'--plan'],text=True));assert p['device_approved']==(dev=='cpu') and not p['actual_execution'] and (p['events'],p['endings'],p['windows'])==(1850,19,24)
        r=subprocess.run(cmd+['--device',dev,'--execute'],capture_output=True,text=True);assert r.returncode==2 and r.stderr=='' and json.loads(r.stdout)['status']=='withheld'

def test_modified_sibling_refused_without_import(tmp_path):
    file=tmp_path/'evaluate_standard_matched.py';file.write_text('raise RuntimeError("synthetic private payload")')
    with pytest.raises(ValueError):m.owned_source(file)
