"""Numeric-only standard schedule/terminal admission tests; no real music or GPU."""
import importlib.util,json,subprocess,sys
from pathlib import Path
import pytest
import torch
from rtttl_gen.compound_training import train_core,_private_run,_atomic_json,load_state,run_lock
from rtttl_gen.compound_model import CompoundTransformer
from rtttl_gen.compound_dataset import CompoundDataset
from rtttl_gen.rtttl import Song,Event
from rtttl_gen.evaluation_protocol import digest,sha_file
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("standard",ROOT/"scripts/train_standard_direct.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_preserves_standard_full_schedule_and_closed_cli():
    for arm,name in m.CONFIGS.items():
        standard=json.loads((ROOT/"configs"/name).read_text())
        before=digest(standard)
        for count in (63,100,200):
            schedule=m.standard_schedule(standard,count)
            assert schedule["planned"]==schedule["updates_per_epoch"]*60 and schedule["epochs"]==60
        assert digest(standard)==before and standard["minimum_real_families"]==100
        script=str(ROOT/"scripts/train_standard_direct.py")
        plan=json.loads(subprocess.check_output([sys.executable,"-I","-B",script,"--arm",arm,"--plan"],text=True))
        assert plan["dataset_approved"] is (arm=="D") and not plan["release_authorized"] and plan["minimum_real_training_families"]==100
        assert subprocess.run([sys.executable,"-I","-B",script,"--arm",arm,"--execute"],capture_output=True).returncode!=0
        assert subprocess.run([sys.executable,"-I","-B",script,"--arm",arm,"--plan","--resume"],capture_output=True).returncode!=0
def make_meta_data(path,n,fixture=False):
    path.mkdir(mode=0o700)
    manifest=[dict(status="retained",id=str(i),family_id=str(i),split="train" if i<n else "validation" if i==n else "test",normalized_id="n"+str(i)) for i in range(n+2)]
    stats=dict(schema="rtttl-v2-release-dataset-v1",fixture_only=fixture,release_dataset_eligible=not fixture,leakage_checks_passed=True,independent_real_families=n+2,split_counts={k:dict(records=x,real_melodies=x,synthetic_exercises=0,families=x) for k,x in (("train",n),("val",1),("test",1))})
    for name,raw in [("manifest.jsonl","".join(json.dumps(r)+"\n" for r in manifest)),("stats.json",json.dumps(stats)),*[(n,"numeric metadata fixture") for n in ["train.jsonl","val.jsonl","tokenizer.json","audit.jsonl"]]]:
        p=path/name;p.write_text(raw);p.chmod(0o600)
    checks={p.name:sha_file(p) for p in path.iterdir()};checks["test.jsonl"]="f"*64
    _atomic_json(path/"checksums.json",checks)
    return sha_file(path/"checksums.json"),sha_file(path/"stats.json")
def test_standard_family_gate_never_test(tmp_path):
    for name,n,fixture,accepted in [("ninety-nine",99,False,False),("hundred",100,False,True),("fixture",100,True,False)]:
        p=tmp_path/name;checks,stats=make_meta_data(p,n,fixture)
        if accepted:
            assert m.verify_training_data(p,checks,stats)[1]==100
            f=p/"test.jsonl";f.write_text("must never read")
            with pytest.raises(ValueError,match="test must not be staged"):m.verify_training_data(p,checks,stats)
        else:
            with pytest.raises(ValueError,match="independent real TRAINING"):m.verify_training_data(p,checks,stats)
def test_actual_direct_numeric_resume_requires_clean_terminal(tmp_path):
    from rtttl_gen.checkpoint_direct import DirectWriter,DirectRefusal
    probe=tmp_path/"probe"
    try:
        w=DirectWriter(probe)
        try:w.write(b"fixture");w.finish()
        finally:w.close()
        probe.unlink()
    except DirectRefusal as e:pytest.skip("actual filesystem refuses direct I/O: "+str(e))
    torch.set_num_threads(1);dev=torch.device("cpu")
    train=CompoundDataset([Song("numeric",120,(Event(60,4),Event(64,4))),Song("numeric",121,(Event(61,4),Event(65,4)))],4)
    val=CompoundDataset([Song("numeric",123,(Event(62,4),Event(67,4)))],4)
    config=dict(seed=42,training=dict(microbatch=1,accumulation=1,epochs=3,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=8,min_delta=.001))
    receipt=dict(schema=m.RUN_SCHEMAS["D"],arm="D",source_commit="a"*40,source_tree="b"*40,checkpoint_io=m.DIRECT_IO,release_authorized=False,test_opened=False)
    identity=digest(receipt)
    def build():
        torch.manual_seed(42);return CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=.1)
    kwargs=dict(train=train,val=val,config=config,identity=identity,device=dev,direct_checkpoint_io=True)
    full=_private_run(tmp_path/"full",create=True);part=_private_run(tmp_path/"part",create=True)
    one=train_core(model=build(),run=full,**kwargs)
    _atomic_json(part/"run.json",receipt)
    first=train_core(model=build(),run=part,stop_after_steps=2,**kwargs)
    ix=json.loads((part/"state-index.json").read_text())
    assert first["step"]==2 and (part/"validation-latest.json").exists()
    status=dict(first,schema=m.STATUS_SCHEMA,identity=identity,release_authorized=False,guard_terminal_verified=False,latest_checkpoint_sha256=ix["latest"]["sha256"])
    _atomic_json(part/"status.json",status)
    ledger={k:sha_file(part/name) for k,name in (("run_sha256","run.json"),("status_sha256","status.json"),("index_sha256","state-index.json"),("updates_sha256","updates.jsonl"),("validation_sha256","validation-latest.json"))}
    ledger.update(latest_checkpoint_sha256=ix["latest"]["sha256"],best_checkpoint_sha256=ix["best"]["sha256"])
    term=dict(status="verified-owned-standard-direct-segment-terminal",arm="D",source_commit=receipt["source_commit"],source_tree=receipt["source_tree"],identity=identity,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,exit_status=0,prior_causal_fp16_smoke_sha256=m.CAUSAL,provisional_sha256="c"*64,unit="rtttl-v2-standard-d-fixture.service",invocation_id="d"*32,step=2,ledger=ledger)
    p=tmp_path/"terminal.json";_atomic_json(p,term)
    def verify():
        return m.verify_resume(part,receipt,p,sha_file(p),ledger["status_sha256"],ledger["index_sha256"],ledger["latest_checkpoint_sha256"])
    with run_lock(part):
        assert verify()==2
        for k,v in [("watchdog_breach",True),("global_swapout_delta",1),("exit_status",1),("scope_absent",False),("source_commit","e"*40),("status","provisional")]:
            _atomic_json(p,dict(term,**{k:v}))
            with pytest.raises(ValueError):verify()
        _atomic_json(p,term)
        assert verify()==2
        final=train_core(model=build(),run=part,resume=True,**kwargs)
    assert final["step"]==one["step"]==6 and final["events_seen"]==one["events_seen"]
    a,b=load_state(full,identity,direct=True),load_state(part,identity,direct=True)
    for k in a["model"]:torch.testing.assert_close(a["model"][k],b["model"][k],rtol=0,atol=0)
    assert a["scheduler"]==b["scheduler"]
    assert json.loads((part/"validation-latest.json").read_text())==json.loads((full/"validation-latest.json").read_text())

def test_standard_progress_complete_patience_cooperative_and_legacy(tmp_path):
    torch.set_num_threads(1);dev=torch.device("cpu")
    train=CompoundDataset([Song("numeric",120,(Event(60,4),Event(64,4))),Song("numeric",121,(Event(61,4),Event(65,4)))],4)
    val=train
    def build():
        torch.manual_seed(42);return CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=.1)
    def run(name,epochs,patience,*,stop=lambda:False,limit=None,progress=True):
        cfg=dict(seed=42,training=dict(microbatch=1,accumulation=1,epochs=epochs,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=patience,min_delta=.001))
        result=train_core(model=build(),train=train,val=val,config=cfg,run=_private_run(tmp_path/name,create=True),identity="a"*64,device=dev,stop_after_steps=limit,stop_requested=stop,validation_fn=lambda *_:dict(bits_per_event=1.0,events=4),record_standard_progress=progress)
        return result
    full=run("full",3,8)
    assert (full["status"],full["step"],full["completed_epochs"],full["stale_validations"],full["stop_reason"])==("complete",6,3,2,"full-schedule")
    patience=run("patience",6,1)
    assert (patience["status"],patience["step"],patience["completed_epochs"],patience["stale_validations"],patience["stop_reason"])==("complete",4,2,1,"patience")
    coop=run("cooperative",6,8,stop=lambda:True)
    assert (coop["status"],coop["step"],coop["completed_epochs"],coop["stale_validations"],coop["stop_reason"])==("cooperative-stop",0,0,0,"cooperative")
    bounded=run("bounded",6,8,limit=1)
    assert (bounded["status"],bounded["step"],bounded["completed_epochs"],bounded["stale_validations"],bounded["stop_reason"])==("pilot-stopped",1,0,0,"segment-update-limit")
    old=run("legacy",2,8,progress=False)
    assert not {"completed_epochs","stale_validations","stop_reason"}.intersection(old)
