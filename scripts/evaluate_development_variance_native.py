#!/usr/bin/env python3
"""Disabled aggregate development-only paired variance producer (native CUDA)."""
import argparse
import gc
import hashlib
import json
import math
import os
import stat
import sys
import time
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
APPROVED_EXECUTION=False
APPROVED_ARGUMENTS=None
APPROVED_SOURCE_ROOT=None
PLAN_PIN=(6224,"dada8fd68a35cb12639aefd1104841bfb746369e8cd88836c3255fe6f4c58465")
# Bound same-scorer reduction order difference, not a model-quality margin.
AGGREGATE_BITS_TOL=2e-5
# Observed dispersion at or close to numerical resolution is unresolved.
SD_RESOLUTION_FLOOR=10*AGGREGATE_BITS_TOL
PHASES={"arguments","source","prior-validation","native-device","output-admission","validation-corpus","configuration","checkpoint-admission","a-model-load","a-scoring","d-model-load","d-scoring","aggregation","result-write"}
PHASE="arguments"


def require(ok):
    if not ok:
        raise ValueError("Exact development-only evidence required")


def mark(phase):
    global PHASE
    require(phase in PHASES)
    PHASE=phase


def source_module(relative,pin,name):
    path=ROOT/relative
    size,sha=pin
    require(path.resolve()==path)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno());raw=f.read(size+1);after=os.fstat(f.fileno());ls=path.lstat()
        def identity(x):
            return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns,x.st_uid,x.st_mode,x.st_nlink)
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and not st.st_mode&0o022 and len(raw)==size and hashlib.sha256(raw).hexdigest()==sha and identity(st)==identity(after)==identity(ls))
    mod=types.ModuleType(name);mod.__file__=str(path);exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


def source_dependencies():
    plan=source_module("scripts/plan_development_native_variance.py",PLAN_PIN,"development_metadata")
    projection=plan.plan()
    require(projection["approved_execution"] is False and projection["phase"]=="development-validation-only")
    direct_a=source_module("scripts/evaluate_standard_v1_a_native.py",plan.SOURCE_PINS["scripts/evaluate_standard_v1_a_native.py"],"native_a_direct")
    common=direct_a.owned_source(ROOT/"scripts/evaluate_standard_matched.py")
    require(direct_a.NATIVE_CUDA_APPROVED is True and direct_a.ARTIFACTS==plan.A["model_artifacts"] and common.PROTOCOL_SHA256==plan.PROTOCOL and common.APPROVED_SELECTION=={})
    planner=source_module("src/rtttl_gen/development_sample_size.py",plan.SOURCE_PINS["src/rtttl_gen/development_sample_size.py"],"development_sample_size_exact")
    return plan,common,direct_a,planner


def selection_pin(plan):
    return {k:plan.D[k] for k in ("identity","best_step","checkpoint_bytes","best_sha256","ledger")} | {"terminal_sha256":plan.D["training_terminal_sha256"]}


def verify_priors(a,p,m):
    results={}
    for arm,term,result,ref,nbytes in (("A",a.a_terminal,a.a_result,p.A,802),("D",a.d_terminal,a.d_result,p.D,842)):
        raw=m.pinned_bytes(term,ref["validation_terminal_sha256"],65536)
        require(len(raw)==nbytes)
        t=json.loads(raw)
        expected=dict(status="verified-owned-standard-matched-validation-terminal",arm=arm,source_commit=ref["validation_source"],source_tree=ref["validation_tree"],provisional_sha256=ref["validation_result_sha256"],exit_status=0,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,gpu_compute_process_count=0,release_authorized=False,generated_output=False)
        require(all(type(t.get(k)) is type(v) and t[k]==v for k,v in expected.items()))
        if arm=="A":
            require(t["artifact_sha256"]==p.A["model_artifacts"]["model.safetensors"][1])
        else:
            require((t["prior_segment_terminal_sha256"],t["selected_checkpoint_sha256"],t["selected_step"])==(p.D["training_terminal_sha256"],p.D["best_sha256"],232))
        # Result byte count was not projected in the independent receipt.
        r=json.loads(m.pinned_bytes(result,ref["validation_result_sha256"],65536))
        require(r["arm"]==arm and r["source_commit"]==ref["validation_source"] and r["validation_sha256"]==p.VAL_MEMBERS["val.jsonl"][1] and r["checksums_sha256"]==p.VAL_MEMBERS["checksums.json"][1] and r["stats_sha256"]==p.VAL_MEMBERS["stats.json"][1] and r["protocol_sha256"]==p.PROTOCOL and r["actual_device"]=="cuda:0" and r["precision"]=="fp32" and r["parameters"]==(2009472 if arm=="A" else 1970943))
        require(all(r[k] is False for k in ("release_authorized","official_ranking","generated_output","guard_terminal_verified")))
        metric=r["metrics"]
        require(metric["protocol_sha256"]==p.PROTOCOL and metric["representation"]==("v1" if arm=="A" else "compound") and (metric["events"],metric["endings"],metric["windows"])==(1850,19,24) and metric["generated_output"] is False and metric["release_authorized"] is False)
        if arm=="A":
            require(r["schema"]=="rtttl-standard-matched-v1-a-native-validation-v1" and r["runtime"]==dict(torch="2.13.0+cu126",cuda="12.6",safetensors="0.8.0",compute=[7,5]) and r["artifact_sha256"]=={k:v[1] for k,v in p.A["model_artifacts"].items()} and r["artifact_revision"]==p.A["model_revision"] and r["legacy_training_membership"]=="unknown")
        else:
            pr=r["provenance"]
            require(r["schema"]=="rtttl-standard-matched-validation-v1" and r["runtime"]==dict(torch="2.13.0+cu126",cuda="12.6",compute=[7,5]) and (pr["terminal_sha256"],pr["artifact_sha256"],pr["selected_step"],pr["selection"])==(p.D["training_terminal_sha256"],p.D["best_sha256"],232,"best"))
        results[arm]=metric
    return results


def score_families(model,songs,rep,device,scorer,protocol):
    rows=[]
    for song in songs:
        metric=scorer(model,[song],representation=rep,device=device,batch_size=4)
        require(metric.get("protocol_sha256")==protocol and metric.get("representation")==rep and metric.get("events")==len(song.events) and metric.get("endings")==1 and metric.get("windows")==math.ceil(len(song.events)/127) and metric.get("generated_output") is False and metric.get("release_authorized") is False)
        rows.append({k:metric[k] for k in ("events","endings","windows","raw_joint_nll_nats","legal_joint_nll_nats")})
    return rows


def aggregate(rows_a,rows_d,priors,planner):
    estimate=planner.plan_from_paired_development_scalars(rows_a,rows_d)
    differences={}
    for arm,rows in (("A",rows_a),("D",rows_d)):
        prior=priors[arm];errors={}
        for kind in ("raw","legal"):
            observed=math.fsum(r[kind+"_joint_nll_nats"] for r in rows)/(1850*math.log(2))
            expected=prior[kind+"_bits_per_event"]
            require(type(expected) in (int,float) and math.isfinite(expected) and abs(observed-expected)<=AGGREGATE_BITS_TOL)
            errors[kind+"_absolute_bits_per_event_error"]=abs(observed-expected)
        differences[arm]=errors
    unresolved=estimate["family_ratio_influence_sd"]<=SD_RESOLUTION_FLOOR or estimate["bootstrap_sd_sensitivity_p10_p90"][0]<=SD_RESOLUTION_FLOOR
    if unresolved:
        for s in estimate["scenarios"]:
            for k in ("plug_in_families","variance_sensitivity_families_p10","variance_sensitivity_families_p90"):
                s[k]=None
    estimate["admission"]="actual-provisional-development-validation-only; independent terminal pending"
    estimate["numerical_resolution"]=dict(status="unresolved" if unresolved else "above-review-floor",sd_floor=SD_RESOLUTION_FLOOR,all_design_sizes_withheld=unresolved)
    return estimate,differences


def admit_arguments(a):
    require(APPROVED_EXECUTION is True and isinstance(APPROVED_ARGUMENTS,dict) and isinstance(APPROVED_SOURCE_ROOT,str) and str(ROOT)==APPROVED_SOURCE_ROOT and isinstance(a.source_commit,str) and len(a.source_commit)==40 and all(c in "0123456789abcdef" for c in a.source_commit))
    keys=("model_dir","data","run","terminal","output","a_terminal","a_result","d_terminal","d_result")
    require(set(APPROVED_ARGUMENTS)==set(keys) and all(isinstance(getattr(a,k,None),Path) and getattr(a,k).is_absolute() and str(getattr(a,k))==APPROVED_ARGUMENTS[k] for k in keys))

def evaluate(a):
    mark("arguments")
    # This must be first: never read source/model/data paths on a disabled job.
    admit_arguments(a)
    mark("source");plan,m,direct_a,planner=source_dependencies();source=m.clean_source_commit(ROOT);require(source==a.source_commit)
    mark("prior-validation");priors=verify_priors(a,plan,m)
    mark("native-device")
    import torch,safetensors
    from rtttl_gen.compound_training import run_lock,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    require(torch.__version__=="2.13.0+cu126" and torch.version.cuda=="12.6" and safetensors.__version__=="0.8.0" and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5) and "sm_75" in torch.cuda.get_arch_list())
    device=torch.device("cuda:0");memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    mark("output-admission")
    for q in (a.model_dir,a.data,a.run,a.output.parent):m.private_dir(q)
    require(a.output.is_absolute() and a.output.resolve()==a.output and not a.output.exists() and not any(a.output.is_relative_to(q) or q.is_relative_to(a.output) for q in (a.model_dir,a.data,a.run,ROOT)))
    mark("validation-corpus");songs,checks,stats,windows=m.read_val(a.data)
    require(windows==24 and len(songs)==19 and all(checks[k]==v[1] and (a.data/k).lstat().st_size==v[0] for k,v in plan.VAL_MEMBERS.items() if k!="checksums.json") and (a.data/"checksums.json").lstat().st_size==571)
    mark("configuration")
    require({q.name for q in a.model_dir.iterdir()}==set(direct_a.ARTIFACTS))
    for name in ("config.json","tokenizer.json"):
        size,sha=direct_a.ARTIFACTS[name];require(len(m.pinned_bytes(a.model_dir/name,sha,size))==size)
    config=json.loads(m.pinned_bytes(a.model_dir/"config.json",direct_a.ARTIFACTS["config.json"][1],118));tok=json.loads(m.pinned_bytes(a.model_dir/"tokenizer.json",direct_a.ARTIFACTS["tokenizer.json"][1],16081))
    require(config==direct_a.CONFIG and tok==EventTokenizer().to_dict())
    dname,dsha,dparams,_=m.CONFIGS["D"];dcpath=ROOT/"configs"/dname;require(m.sha_file(dcpath)==dsha);dcfg=json.loads(dcpath.read_text())
    pin=selection_pin(plan);arg=types.SimpleNamespace(arm="D",run=a.run,terminal=a.terminal,terminal_sha256=pin["terminal_sha256"],artifact_sha256=pin["best_sha256"])
    def ready(model,params):
        require(model.parameter_count()==params and all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in model.parameters()))
        model.to(device).eval();require(all(p.device.type=="cuda" and p.dtype==torch.float32 for p in model.parameters()));return model
    mark("checkpoint-admission")
    with run_lock(a.run):
        _,identity,ptr,_=m.verify_selected(arg,pin,checks,stats,dcfg)
        mark("a-model-load");amodel=TransformerLM(**config);raw=direct_a.direct_bytes(a.model_dir/"model.safetensors",*direct_a.ARTIFACTS["model.safetensors"]);direct_a.load_exact_tied_v1(amodel,raw);del raw;amodel=ready(amodel,2009472)
        mark("a-scoring");torch.cuda.synchronize();start=time.monotonic();arows=score_families(amodel,songs,"v1",device,evaluate_matched,plan.PROTOCOL);torch.cuda.synchronize();a_seconds=time.monotonic()-start;del amodel;gc.collect();torch.cuda.empty_cache()
        mark("d-model-load");state=m.load_owned_state(a.run/ptr["file"],ptr,identity,pin["checkpoint_bytes"]);dmodel=CompoundTransformer(**dcfg["model"]);dmodel.load_state_dict(state["model"],strict=True);del state;dmodel=ready(dmodel,dparams)
        mark("d-scoring");torch.cuda.synchronize();start=time.monotonic();drows=score_families(dmodel,songs,"compound",device,evaluate_matched,plan.PROTOCOL);torch.cuda.synchronize();d_seconds=time.monotonic()-start;del dmodel;gc.collect();torch.cuda.empty_cache()
        mark("aggregation");estimate,errors=aggregate(arows,drows,priors,planner);del arows,drows,songs
        report=dict(schema="rtttl-development-native-variance-provisional-v1",phase="development-validation-only",source_commit=source,protocol_sha256=plan.PROTOCOL,validation_sha256=plan.VAL_MEMBERS["val.jsonl"][1],checksums_sha256=plan.VAL_MEMBERS["checksums.json"][1],a_validation_terminal_sha256=plan.A["validation_terminal_sha256"],a_validation_result_sha256=plan.A["validation_result_sha256"],d_validation_terminal_sha256=plan.D["validation_terminal_sha256"],d_validation_result_sha256=plan.D["validation_result_sha256"],d_training_terminal_sha256=pin["terminal_sha256"],d_best_sha256=pin["best_sha256"],d_best_step=232,a_artifact_sha256=direct_a.ARTIFACTS["model.safetensors"][1],actual_device="cuda:0",precision="fp32",runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,safetensors=safetensors.__version__,compute=[7,5]),gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=dict(A=a_seconds,D=d_seconds),aggregate_crosscheck=errors,aggregate_bits_tolerance=AGGREGATE_BITS_TOL,planning=estimate,legacy_training_membership="unknown",per_family_output=False,generated_output=False,release_authorized=False,guard_terminal_verified=False)
        mark("result-write");a.output.mkdir(mode=0o700);_atomic_json(a.output/"development-variance.json",report)
        print(json.dumps(dict(status="provisional-development-variance",receipt_sha256=m.sha_file(a.output/"development-variance.json"),generated_output=False,release_authorized=False,guard_terminal_verified=False)))


def main():
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    for k in ("model-dir","data","run","terminal","output","a-terminal","a-result","d-terminal","d-result"):p.add_argument("--"+k,type=Path)
    p.add_argument("--source-commit")
    try:
        a=p.parse_args()
        if a.plan:
            print(json.dumps(dict(status="disabled-source-candidate",actual_execution=False,approved_execution=APPROVED_EXECUTION,phase="development-validation-only",families=19,events=1850,endings=19,windows=24,generated_output=False,release_authorized=False)));return 0
        evaluate(a);return 0
    except Exception as exc:
        category=next((name for cls,name in ((ValueError,"validation"),(OSError,"os"),(ImportError,"import"),(RuntimeError,"runtime"),(MemoryError,"memory"),(KeyError,"key"),(TypeError,"type"),(AssertionError,"assertion")) if isinstance(exc,cls)),"unexpected")
        print(json.dumps(dict(schema="rtttl-development-variance-child-withheld-v1",status="withheld",phase=PHASE,category=category,actual_native_proof=False,generated_output=False,release_authorized=False)))
        return 2

if __name__=="__main__":
    raise SystemExit(main())
