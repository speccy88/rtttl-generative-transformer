"""Numeric-only source tests; no physical CUDA or actual corpus training."""
import importlib.util,json,subprocess,sys
from pathlib import Path
import pytest
import torch
from rtttl_gen.compound_training import train_core,_private_run,_atomic_json,load_state
from rtttl_gen.compound_model import CompoundTransformer
from rtttl_gen.compound_dataset import CompoundDataset
from rtttl_gen.rtttl import Song,Event
from rtttl_gen.evaluation_protocol import digest,sha_file
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("exploratory",ROOT/"scripts/train_exploratory.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_exact_exploratory_schedule_policy_standard_unchanged():
    for name in m.CONFIGS.values():
        standard=json.loads((ROOT/"configs"/name).read_text())
        c,s=m.exploratory_config(standard,63)
        assert s["standard_planned"]==120 and s["planned"]==200 and c["training"]["epochs"]==100
        assert standard["minimum_real_families"]==100 and standard["training"]["epochs"]==60
        assert all(c["training"][k]==v for k,v in standard["training"].items() if k!="epochs")
        c,s=m.exploratory_config(standard,200)
        assert c==standard and s["planned"]==s["standard_planned"] and s["planned"]>=200
def test_plan_declared_nonrelease_and_resume_pin_requirements():
    for arm in ("C","D"):
        cmd=[sys.executable,"-B",str(ROOT/"scripts/train_exploratory.py"),"--arm",arm,"--plan"]
        result=json.loads(subprocess.check_output(cmd,text=True))
        assert result["schema"]==m.SCHEMA and result["schema"] not in ("rtttl-v1-release-run-v1","rtttl-compound-run-v1")
        assert result["validation_only"] and result["private_checkpoint"] and not result["release_eligible"] and not result["actual_dispatch"]
        assert subprocess.run(cmd+["--resume"],capture_output=True).returncode!=0
        assert subprocess.run(cmd+["--prior-status-sha256","a"*64],capture_output=True).returncode!=0
        assert subprocess.run(cmd+["--segment-updates","201"],capture_output=True).returncode!=0

def test_actual_numeric_resume_with_exact_prior_status_checkpoint_and_val(tmp_path):
    # Exploratory direct-only mode must refuse filesystems without reported
    # DIO alignment. Standard buffered resume tests remain independent.
    try:
        from rtttl_gen.checkpoint_direct import DirectWriter,DirectRefusal
    except ImportError:pytest.skip("Linux direct I/O unavailable")
    probe=tmp_path/"direct-probe"
    try:
        writer=DirectWriter(probe)
        try:writer.write(b"numeric");writer.finish()
        finally:writer.close()
        probe.unlink()
    except DirectRefusal as e:pytest.skip("Actual filesystem refuses direct I/O: "+str(e))
    torch.set_num_threads(1)
    train=CompoundDataset([Song("numeric",120,(Event(60,4),Event(64,4))),Song("numeric",121,(Event(61,4),Event(65,4)))],4)
    val=CompoundDataset([Song("numeric",123,(Event(62,4),Event(67,4)))],4)
    config=dict(seed=42,training=dict(microbatch=1,accumulation=1,epochs=3,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=8,min_delta=.001))
    receipt=dict(schema=m.SCHEMA,arm="D",release_eligible=False,official_checkpoint_reuse_forbidden=True,test_opened=False)
    identity=digest(receipt);dev=torch.device("cpu")
    def build():
        torch.manual_seed(42)
        return CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=.1)
    kwargs=dict(train=train,val=val,config=config,identity=identity,device=dev)
    full=_private_run(tmp_path/"full",create=True);part=_private_run(tmp_path/"part",create=True)
    one=train_core(model=build(),run=full,**kwargs)
    _atomic_json(part/"run.json",receipt)
    first=train_core(model=build(),run=part,stop_after_steps=2,**kwargs)
    ix=json.loads((part/"state-index.json").read_text())
    assert first["step"]==2 and (part/"validation-latest.json").exists()
    status=dict(first,schema=m.STATUS_SCHEMA,identity=identity,release_eligible=False,guard_terminal_verified=False,latest_checkpoint_sha256=ix["latest"]["sha256"])
    _atomic_json(part/"status.json",status);ss=sha_file(part/"status.json");cp=ix["latest"]["sha256"]
    assert m.verify_resume(part,receipt,ss,cp)==2
    for wrong in ("f"*64,"0"*64):
        with pytest.raises(ValueError):m.verify_resume(part,receipt,wrong,cp)
        with pytest.raises(ValueError):m.verify_resume(part,receipt,ss,wrong)
    with pytest.raises(ValueError):m.verify_resume(part,dict(receipt,schema="rtttl-compound-run-v1"),ss,cp)
    final=train_core(model=build(),run=part,resume=True,**kwargs)
    assert final["step"]==one["step"]==6 and final["events_seen"]==one["events_seen"]
    a,b=load_state(full,identity),load_state(part,identity)
    for k in a["model"]:torch.testing.assert_close(a["model"][k],b["model"][k],rtol=0,atol=0)
    assert a["scheduler"]==b["scheduler"]
    assert json.loads((part/"validation-latest.json").read_text())==json.loads((full/"validation-latest.json").read_text())
