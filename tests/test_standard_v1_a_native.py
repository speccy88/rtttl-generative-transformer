"""Numeric synthetic only: direct safetensors, known tied alias, isolated plans."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1];script=ROOT/'scripts/evaluate_standard_v1_a_native.py'
spec=importlib.util.spec_from_file_location('v1_native',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_native_plan_and_closed_cpu_refusal():
    for dev in ('cpu','cuda'):
        cmd=[sys.executable,'-I','-B',str(script),'--device',dev]
        p=json.loads(subprocess.check_output(cmd+['--plan'],text=True));assert p['device_approved']==(dev=='cuda') and not p['actual_execution'] and (p['events'],p['endings'],p['windows'])==(1850,19,24)
        r=subprocess.run(cmd+['--execute'],capture_output=True,text=True);assert r.returncode==2 and not r.stderr and json.loads(r.stdout)['phase']=='arguments'
    common=m.owned_source(ROOT/'scripts/evaluate_standard_matched.py');assert common.PROTOCOL_SHA256=='d16cc722c2820bbe50522b819f2ff14773df5f83c0dc7bb985542860be79a653'
def test_inert_numeric_direct_safetensors_roundtrip(tmp_path):
    import torch
    from safetensors.torch import save_model,save
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.checkpoint_direct import DirectWriter,DirectRefusal
    cfg=dict(vocab_size=12,context_length=8,d_model=8,n_layers=1,n_heads=2,dropout=0.);torch.manual_seed(42);source=TransformerLM(**cfg).eval();p=tmp_path/'numeric.safetensors';save_model(source,str(p));raw=p.read_bytes();p.unlink();sha=hashlib.sha256(raw).hexdigest()
    try:
        w=DirectWriter(p);w.write(raw);assert w.finish()==sha;w.close()
    except DirectRefusal as exc:pytest.skip('actual direct I/O unsupported: '+str(exc))
    target=TransformerLM(**cfg).eval();m.load_exact_tied_v1(target,m.direct_bytes(p,len(raw),sha));assert target.lm_head.weight is target.token_embedding.weight
    with torch.no_grad():assert torch.equal(source(torch.tensor([[0,1,2]])),target(torch.tensor([[0,1,2]])))
    for bad,size in [('a'*64,len(raw)),(sha,len(raw)+1)]:
        with pytest.raises(ValueError):m.direct_bytes(p,size,bad)
    malformed={k:t.detach().clone() for k,t in source.state_dict().items()};malformed.pop('lm_head.weight');malformed.pop('position_embedding.weight')
    with pytest.raises(ValueError):m.load_exact_tied_v1(target,save(malformed))
