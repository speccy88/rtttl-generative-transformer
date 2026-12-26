"""Original numerical source fixtures; no actual real music/model training."""
import json
from copy import deepcopy
import pytest
import torch
from rtttl_gen.rtttl import Song,Event,song_to_dict
from rtttl_gen.compound_editor import BidirectionalEditor,EditorDataset
from rtttl_gen.editor_training import validate_editor,editor_train_core,fixed_example,pitched_real_training_families,VALIDATION_SHA
from rtttl_gen.compound_training import load_state,_private_run
from rtttl_gen.evaluation_protocol import sha_file

def songs():
    return [Song("numeric",120+i,tuple(Event(None if j%4==0 else 60+(i+j)%9,8,bool(j%2)) for j in range(5+i))) for i in range(5)]
def tiny():
    return BidirectionalEditor(context_events=16,d_model=16,n_layers=1,n_heads=2,dropout=.1)
def test_validation_fixed_strata_denominators_and_locks():
    m=tiny();x=songs();v=validate_editor(m,x,torch.device("cpu"),2)
    assert v["protocol_sha256"]==VALIDATION_SHA and v["pitched_songs"]==5
    for k,r in v["corruption_strata"].items():
        assert r["spans"]==r["lock_checked_spans"]==r["lock_passed_spans"]==5
        assert r["targets"]==r["clean_notes"]+r["corrupted_notes"]+r["masked_notes"]
    assert v["corruption_strata"]["clean"]["unchanged_accuracy_observed_only"]==1
    assert v["corruption_strata"]["masked"]["unchanged_accuracy_observed_only"] is None
    assert v["corruption_strata"]["semitone"]["unchanged_accuracy_observed_only"]==0
    assert v["acoustic_accuracy"] is None and not v["generated_output"]
    assert [(fixed_example(x[0],0,k,16).start,fixed_example(x[0],0,k,16).end) for k in v["corruption_strata"]].count((fixed_example(x[0],0,"clean",16).start,fixed_example(x[0],0,"clean",16).end))==5
def test_deterministic_owned_resume(tmp_path):
    torch.manual_seed(99);initial=tiny().state_dict()
    c=dict(seed=42,training=dict(microbatch=1,accumulation=2,epochs=2,learning_rate=.001,weight_decay=.01,gradient_clip=1.,checkpoint_every=1,patience=8,precision="fp32"))
    ds=EditorDataset(songs(),context_events=16,seed=42)
    d=torch.device("cpu");full=tiny();full.load_state_dict(initial)
    a=_private_run(tmp_path/"a",create=True);b=_private_run(tmp_path/"b",create=True)
    identity="a"*64
    f=editor_train_core(model=full,train=ds,val=songs(),config=c,run=a,identity=identity,device=d)
    partial=tiny();partial.load_state_dict(initial)
    p=editor_train_core(model=partial,train=ds,val=songs(),config=c,run=b,identity=identity,device=d,stop_after_steps=2)
    assert p["status"]=="pilot-stopped" and p["step"]==2
    resumed=tiny()
    q=editor_train_core(model=resumed,train=ds,val=songs(),config=c,run=b,identity=identity,device=d,resume=True)
    assert f["step"]==q["step"]==6 and f["selected_pitch_targets_seen"]==q["selected_pitch_targets_seen"]
    assert f["best_validation_nll_per_selected_pitch"]==q["best_validation_nll_per_selected_pitch"]
    for k,v in full.state_dict().items():torch.testing.assert_close(v,resumed.state_dict()[k],rtol=0,atol=0)
    def match(x,y):
        if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,rtol=0,atol=0)
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:match(x[k],y[k])
        elif isinstance(x,(tuple,list)):
            assert len(x)==len(y)
            for a,b in zip(x,y):match(a,b)
        else:assert x==y
    match(load_state(a,identity)["optimizer"],load_state(b,identity)["optimizer"])
def test_pitched_family_gate_excludes_synthetic_and_all_rest(tmp_path):
    x=songs()[:3]+[Song("rest",120,(Event(None,8),))]
    rows=[dict(family_id=k,provenance={"synthetic":syn},song=song_to_dict(s)) for k,syn,s in zip(["one","one","two","three"],[False,False,True,False],x)]
    f=tmp_path/"train.jsonl";f.write_text("".join(json.dumps(r)+"\n" for r in rows))
    proof={"verified":{"train.jsonl":sha_file(f)}}
    assert pitched_real_training_families(tmp_path,proof,x)==1
    f.write_text("{}\n")
    with pytest.raises(ValueError,match="drift"):pitched_real_training_families(tmp_path,proof,x)

def test_cli_plan_and_cpu_refusal(tmp_path):
    import subprocess,sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    cmd=[sys.executable,"-B",str(root/"scripts/train_editor.py"),"--config",str(root/"configs/editor_job_5m.json")]
    plan=subprocess.run(cmd+["--plan"],capture_output=True,text=True,check=True)
    assert json.loads(plan.stdout)["training_started"] is False
    if not torch.cuda.is_available():
        out=tmp_path/"never-created"
        r=subprocess.run(cmd+["--execute","--data",str(tmp_path/"never-read"),"--run",str(out),"--checksums-sha256","a"*64],text=True,capture_output=True)
        assert r.returncode!=0 and "no fallback" in r.stderr and not out.exists()
