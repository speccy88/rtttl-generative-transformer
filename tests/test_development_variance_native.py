import importlib.util,json,math,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/evaluate_development_variance_native.py"
spec=importlib.util.spec_from_file_location("native_variance",SCRIPT);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_disabled_before_any_dependencies(monkeypatch):
    monkeypatch.setattr(m,"source_dependencies",lambda:pytest.fail("disabled must not access source"))
    with pytest.raises(ValueError):m.evaluate(SimpleNamespace())
    cmd=[sys.executable,"-I","-B",str(SCRIPT)]
    p=json.loads(subprocess.check_output(cmd+["--plan"],text=True))
    assert p["approved_execution"] is False
    r=subprocess.run(cmd+["--execute","--data","/never/read"],capture_output=True,text=True)
    assert r.returncode==2 and not r.stderr and json.loads(r.stdout)["phase"]=="arguments"

def test_exact_reviewed_dependency_source_only():
    p,c,a,calc=m.source_dependencies()
    assert c.PROTOCOL_SHA256==p.PROTOCOL and a.ARTIFACTS==p.A["model_artifacts"] and calc.FAMILIES==19
    assert m.selection_pin(p)["best_step"]==232

def fixture(shift=.2):
    sizes=[200]*5+[61]*10+[60]*4
    a=[dict(events=n,endings=1,windows=math.ceil(n/127),raw_joint_nll_nats=n*5*math.log(2),legal_joint_nll_nats=n*4*math.log(2)) for n in sizes]
    d=[dict(r,raw_joint_nll_nats=r["raw_joint_nll_nats"]+(-1)**i*shift*r["events"]*math.log(2)) for i,r in enumerate(a)]
    refs={arm:{k+"_bits_per_event":math.fsum(r[k+"_joint_nll_nats"] for r in rows)/(1850*math.log(2)) for k in ("raw","legal")} for arm,rows in (("A",a),("D",d))}
    return a,d,refs

def test_provisional_aggregate_and_crosscheck():
    from rtttl_gen import development_sample_size as calc
    a,d,refs=fixture();estimate,errors=m.aggregate(a,d,refs,calc)
    assert estimate["admission"].startswith("actual-provisional") and estimate["numerical_resolution"]["status"]=="above-review-floor"
    assert all(v==0 for arm in errors.values() for v in arm.values())
    assert not estimate["target_selected"] and not estimate["test_opened"]
    refs["D"]["raw_bits_per_event"]+=.01
    with pytest.raises(ValueError):m.aggregate(a,d,refs,calc)

@pytest.mark.parametrize("shift",[0.,1e-8])
def test_near_zero_unresolved_all_sizes_withheld(shift):
    from rtttl_gen import development_sample_size as calc
    a,d,refs=fixture(shift);estimate,_=m.aggregate(a,d,refs,calc)
    assert estimate["numerical_resolution"]["all_design_sizes_withheld"]
    assert all(s[k] is None for s in estimate["scenarios"] for k in ("plug_in_families","variance_sensitivity_families_p10","variance_sensitivity_families_p90"))

def test_scalar_scoring_drops_noncontract_fields():
    songs=[SimpleNamespace(events=[None]*2),SimpleNamespace(events=[None]*128)]
    def scorer(model,items,*,representation,device,batch_size):
        n=len(items[0].events)
        return dict(events=n,endings=1,windows=math.ceil(n/127),raw_joint_nll_nats=2.,legal_joint_nll_nats=1.,protocol_sha256="fixture",representation=representation,generated_output=False,release_authorized=False,private_fixture_id="never serialized")
    rows=m.score_families(None,songs,"v1","not-a-real-device",scorer,"fixture")
    assert [r["windows"] for r in rows]==[1,2]
    assert all(set(r)=={"events","endings","windows","raw_joint_nll_nats","legal_joint_nll_nats"} for r in rows)

def test_prior_exact_digest_requests_and_typed_cleanup_refusal():
    p,_,_,_=m.source_dependencies()
    a=SimpleNamespace(a_terminal="A-t",a_result="A-r",d_terminal="D-t",d_result="D-r")
    rosters={}
    for arm,ref,size in (("A",p.A,802),("D",p.D,842)):
        t=dict(status="verified-owned-standard-matched-validation-terminal",arm=arm,source_commit=ref["validation_source"],source_tree=ref["validation_tree"],provisional_sha256=ref["validation_result_sha256"],exit_status=0,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,gpu_compute_process_count=0,release_authorized=False,generated_output=False)
        if arm=="A":t["artifact_sha256"]=p.A["model_artifacts"]["model.safetensors"][1]
        else:t.update(prior_segment_terminal_sha256=p.D["training_terminal_sha256"],selected_checkpoint_sha256=p.D["best_sha256"],selected_step=232)
        # Reconstructed inert schema only, simulated digest-verifier boundary.
        raw=json.dumps(t).encode().ljust(size,b" ")
        r=dict(arm=arm,source_commit=ref["validation_source"],validation_sha256=p.VAL_MEMBERS["val.jsonl"][1],checksums_sha256=p.VAL_MEMBERS["checksums.json"][1],stats_sha256=p.VAL_MEMBERS["stats.json"][1],protocol_sha256=p.PROTOCOL,actual_device="cuda:0",precision="fp32",parameters=2009472 if arm=="A" else 1970943,release_authorized=False,official_ranking=False,generated_output=False,guard_terminal_verified=False,metrics=dict(protocol_sha256=p.PROTOCOL,representation="v1" if arm=="A" else "compound",events=1850,endings=19,windows=24,generated_output=False,release_authorized=False))
        r["runtime"]=dict(torch="2.13.0+cu126",cuda="12.6",compute=[7,5])
        if arm=="A":
            r.update(schema="rtttl-standard-matched-v1-a-native-validation-v1",artifact_sha256={k:v[1] for k,v in p.A["model_artifacts"].items()},artifact_revision=p.A["model_revision"],legacy_training_membership="unknown");r["runtime"]["safetensors"]="0.8.0"
        else:r.update(schema="rtttl-standard-matched-validation-v1",provenance=dict(terminal_sha256=p.D["training_terminal_sha256"],artifact_sha256=p.D["best_sha256"],selected_step=232,selection="best"))
        rosters[arm+"-t"]=(ref["validation_terminal_sha256"],raw)
        rosters[arm+"-r"]=(ref["validation_result_sha256"],json.dumps(r).encode())
    def reader(path,sha,max_bytes):
        expected,raw=rosters[path]
        assert expected==sha and len(raw)<=max_bytes
        return raw
    fake=SimpleNamespace(pinned_bytes=reader)
    assert set(m.verify_priors(a,p,fake))=={"A","D"}
    sha,raw=rosters["A-t"];t=json.loads(raw);t["exit_status"]=False;rosters["A-t"]=(sha,json.dumps(t).encode().ljust(802,b" "))
    with pytest.raises(ValueError):m.verify_priors(a,p,fake)

def test_exact_child_path_and_source_pins_before_dependencies(monkeypatch):
    keys=("model_dir","data","run","terminal","output","a_terminal","a_result","d_terminal","d_result")
    args=SimpleNamespace(**{k:Path("/fixture")/k for k in keys})
    monkeypatch.setattr(m,"APPROVED_EXECUTION",True)
    with pytest.raises(ValueError):m.admit_arguments(args)
    monkeypatch.setattr(m,"APPROVED_ARGUMENTS",{k:str(getattr(args,k)) for k in keys})
    monkeypatch.setattr(m,"APPROVED_SOURCE_ROOT",str(ROOT));args.source_commit="a"*40
    m.admit_arguments(args)
    args.data=Path("/other")
    with pytest.raises(ValueError):m.admit_arguments(args)
