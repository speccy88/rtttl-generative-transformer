"""Metadata and numeric-only source tests, no actual V1 weights or corpus."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from rtttl_gen.tokenizer import EventTokenizer
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("exploratory_matched",ROOT/"scripts/evaluate_exploratory_matched.py")
m=importlib.util.module_from_spec(spec);sys.path.insert(0,str(ROOT/"scripts"));spec.loader.exec_module(m)
def test_exact_plan_and_v1_source_serialization():
    for arm in ("A","C","D"):
        data=json.loads(subprocess.check_output([sys.executable,"-B",str(ROOT/"scripts/evaluate_exploratory_matched.py"),"--arm",arm,"--plan"],text=True))
        assert (data["events"],data["endings"],data["windows"])==(1561,12,17)
        assert not data["actual_dispatch"] and not data["final_test_opened"] and not data["generated_output"] and not data["release_authorized"]
    cfg=json.loads((ROOT/"configs"/"v1_release_job_2m.json").read_text())["model"]
    for value,sha in ((cfg,m.BASE_CONFIG),(EventTokenizer().to_dict(),m.BASE_TOKENIZER)):
        assert hashlib.sha256((json.dumps(value,indent=2)+"\n").encode()).hexdigest()==sha
def test_independent_clean_terminal_selection_binding(tmp_path):
    run=tmp_path/"run";run.mkdir(mode=0o700)
    commit=m.DIRECT_TRAINING_COMMIT;tree=m.DIRECT_TRAINING_TREE;artifact="c"*64
    def put(path,v):
        path.write_text(json.dumps(v)+"\n");path.chmod(0o600)
        return hashlib.sha256(path.read_bytes()).hexdigest()
    r=dict(schema=m.SCHEMA,checkpoint_io=m.DIRECT_IO,arm="C",source_commit=commit,release_eligible=False,official_checkpoint_reuse_forbidden=True,test_opened=False,corpus=dict(checksums_sha256=m.CHECKSUMS),training_real_families=67,training_original_events=7541,validation_real_families=12,validation_original_events=1561,runtime=dict(torch="2.13.0+cu126",compute=[7,5]))
    identity=m.digest(r);rsha=put(run/"run.json",r)
    status=dict(schema=m.STATUS_SCHEMA,identity=identity,status="pilot-stopped",step=20,release_eligible=False,guard_terminal_verified=False,latest_checkpoint_sha256=artifact)
    ssha=put(run/"status.json",status)
    p=dict(schema="rtttl-compound-training-v1",identity=identity,step=20,sha256=artifact,file="state-%09d-%s.pt"%(20,artifact))
    isha=put(run/"state-index.json",{"latest":p,"best":p})
    ledger=dict(run_sha256=rsha,status_sha256=ssha,index_sha256=isha,updates_sha256="d"*64,validation_sha256="e"*64,latest_checkpoint_sha256=artifact,best_checkpoint_sha256=artifact)
    t=dict(status="verified-owned-exploratory-segment-terminal",arm="C",source_commit=commit,source_tree=tree,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,exit_status=0,prior_causal_fp16_smoke_sha256=m.CAUSAL,provisional_sha256="f"*64,unit="rtttl-v2-exploratory-c-test.service",invocation_id="a"*32,identity=identity,step=20,ledger=ledger)
    term=tmp_path/"terminal.json";tsha=put(term,t)
    a=SimpleNamespace(run=run,terminal=term,terminal_sha256=tsha,arm="C",training_commit=commit,training_tree=tree,selection="best",artifact_sha256=artifact)
    assert m.verify_selected(a)[2]["sha256"]==artifact
    for patch in (dict(watchdog_breach=True),dict(global_swapout_delta=1),dict(scope_absent=False),dict(exit_status=1),dict(source_tree="c"*40)):
        a.terminal_sha256=put(term,dict(t,**patch))
        with pytest.raises(ValueError):m.verify_selected(a)
    a.terminal_sha256=put(term,t)
    a.training_commit="5cea2b31b826386015570d91d2eebc820773c833"
    with pytest.raises(ValueError,match="direct training source"):m.verify_selected(a)
    a.training_commit=commit
    bad_rsha=put(run/"run.json",dict(r,checkpoint_io="buffered"))
    a.terminal_sha256=put(term,dict(t,ledger=dict(ledger,run_sha256=bad_rsha)))
    with pytest.raises(ValueError,match="nonrelease run identity"):m.verify_selected(a)
    put(run/"run.json",r);a.terminal_sha256=put(term,t)
    a.artifact_sha256="a"*64
    with pytest.raises(ValueError):m.verify_selected(a)
def test_heldout_roster_refuses_without_read(tmp_path):
    data=tmp_path/"data";data.mkdir(mode=0o700);(data/"test.jsonl").write_text("never read")
    with pytest.raises(ValueError,match="Heldout content"):m.read_val(data)

def test_direct_owned_numeric_checkpoint_roundtrip_and_refusal(tmp_path):
    import torch
    from rtttl_gen.checkpoint_direct import DirectRefusal,save_direct_state
    identity="a"*64;p=tmp_path/"state.pt";state=dict(identity=identity,step=4,events_seen=16,model={"numeric":torch.arange(1024)})
    try:sha=save_direct_state(p,state,torch.save)
    except DirectRefusal as e:pytest.skip("Actual filesystem refuses direct I/O: "+str(e))
    pointer=dict(sha256=sha,step=4)
    got=m.load_owned_state(p,pointer,identity)
    assert torch.equal(got["model"]["numeric"],state["model"]["numeric"]) and got["events_seen"]==16
    with pytest.raises(ValueError,match="digest"):m.load_owned_state(p,dict(pointer,sha256="b"*64),identity)
    with pytest.raises(ValueError,match="state mismatch"):m.load_owned_state(p,pointer,"b"*64)
    with p.open("r+b") as f:f.seek(0);f.write(b"X");f.flush()
    with pytest.raises(ValueError,match="digest"):m.load_owned_state(p,pointer,identity)
