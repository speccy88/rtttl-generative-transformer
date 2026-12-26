#!/usr/bin/env python3
"""Private standard C/D likelihood-only validation; no generation or release."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
import time
# Closed scalar child diagnostics. Never serialize exception messages,
# paths, inputs, tensors, raw stderr, or traceback data.
PHASES=frozenset(("bootstrap","arguments","native-import","native-device","source-identity","validation-corpus","output-admission","checkpoint-admission","configuration","checkpoint-load","model-load","evaluation-setup","scoring","result-write"))
FAILURES=frozenset(("import","os","validation","runtime","key","type","memory","assertion","unexpected"))
PHASE="bootstrap"
def mark(phase):
    global PHASE
    if phase not in PHASES:raise ValueError("closed diagnostic phase")
    PHASE=phase
def failure_category(exc):
    for kind,name in ((ImportError,"import"),(OSError,"os"),(MemoryError,"memory"),(ValueError,"validation"),(RuntimeError,"runtime"),(KeyError,"key"),(TypeError,"type"),(AssertionError,"assertion")):
        if isinstance(exc,kind):return name
    return "unexpected"
def withheld(phase,category):
    if phase not in PHASES or category not in FAILURES:raise ValueError("closed diagnostic category")
    return dict(schema="rtttl-matched-child-withheld-v1",status="withheld",phase=phase,category=category,actual_native_proof=False,release_authorized=False,generated_output=False)
def emit_withheld(phase,category):
    print(json.dumps(withheld(phase,category),separators=(",",":")));return 2
ROOT=Path(__file__).resolve().parents[1]
try:
    # Only tracked package imports; no sibling imports under -I.
    sys.path.insert(0,str(ROOT/"src"))
    from rtttl_gen.evaluation_protocol import digest,sha_file,clean_source_commit,SHA
    from rtttl_gen.matched_protocol import PROTOCOL_SHA256,CONTEXT_EVENTS
except Exception as exc:
    if __name__=="__main__":sys.exit(emit_withheld("bootstrap",failure_category(exc)))
    raise
CHECKSUMS="73771b0369cf0c34f1740848a51ef519c4462ff417f7a1a398a693e9a57727ff"
STATS="486238680eb3a46772bd397dbb0958faf10c14bb78d0a1bf1204c9fad005908c"
CAUSAL="3ee558279b2a91405aece40c9d370acc2f2d2fd4559e6758a4b9ec4b12aa0d88"
SOURCES={"C":("0214eba2f6d76f56cf6c7a9717583ae9f234ab1f","32214cf8071006b695b60b0c7d232cfdff13e7cb"),"D":("25f7d304b8e9c898b7b81d25b20a9f9c30fe4335","789799577d04806433006d541954e46c817b27c2")}
CONFIGS={"C":("v1_release_job_2m.json","2b69a6e0667b661ab9e5b16400711d8faed3e4b7cf13136c669a66be4855960c",2009472,"rtttl-v1-release-run-v1"),"D":("compound_job_2m.json","eb1d43740712ec8976d0ac13a7580f9e9a481238aa27162b294e0ba4c47db0b7",1970943,"rtttl-compound-run-v1")}
# Independently certified completed C only, exact best step232. D/A disabled.
# Review exact source/outer and separately authorize physical launch.
APPROVED_SELECTION={
    "C": {
        "best_sha256": "6340e1fd0fc554e24a9643b87a73b4587d5f0cf03e2b09645e73ee28ce752cd9",
        "best_step": 232,
        "checkpoint_bytes": 24186203,
        "identity": "505d927f06bec7bb6b73c1f955bea5181ea513f4589ad453bb8be17f535f2fa6",
        "ledger": {
            "best_checkpoint_sha256": "6340e1fd0fc554e24a9643b87a73b4587d5f0cf03e2b09645e73ee28ce752cd9",
            "index_sha256": "7fb6a98e1a317c265bc27fa2bb5471bf6ea68067cd3a79f3faec5119b8267e8d",
            "latest_checkpoint_sha256": "11bb197416675417a9a23b5837973ad0ab19f37d2c841c853979be01638ed232",
            "run_sha256": "2e63171bb5bbfec63149b12adfe15a4bf59283282ab9922b9677fc70bc3da86a",
            "status_sha256": "33729a75b53a105198f5bf6af1b4c4a8ad5457b200deb1f7139e5f740a93355a",
            "updates_sha256": "7e43758bfd9708ba5cf8a6fbc03e3f50e691809c75b1baef6213ad77065c87f0",
            "validation_sha256": "f65b67ad59f5b86ce15bfd34858350c9eec094f97755c13e694626fd83683fc9"
        },
        "terminal_sha256": "92a95657992492bb8692c0c258b0292fce18bcd9885595460e59e5de6c1eee12"
    }
}
DIRECT_IO="linux-odirect-sha256-v1"
REPORT="rtttl-standard-matched-validation-v1"
LEDGER_KEYS={"run_sha256","status_sha256","index_sha256","updates_sha256","validation_sha256","latest_checkpoint_sha256","best_checkpoint_sha256"}
def require(ok):
    if not ok:raise ValueError("Exact reviewed standard validation evidence required")
def finite(x):return type(x) in (float,int) and math.isfinite(x) and x>=0
def complete_reason(reason,epochs,stale,patience):
    return (type(epochs) is int and type(stale) is int and type(patience) is int and 0<epochs<=60 and 0<=stale<=min(epochs-1,patience) and ((reason=="full-schedule" and epochs==60) or (reason=="patience" and epochs<60 and stale==patience)))
def private_dir(p):
    p=Path(p)
    st=p.lstat()
    if not p.is_absolute() or p.resolve()!=p or not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o700:raise ValueError("Private canonical directory required")
def pinned_bytes(p,sha,max_bytes):
    if not isinstance(sha,str) or not SHA.fullmatch(sha):raise ValueError("Exact SHA required")
    p=Path(p)
    if not p.is_absolute() or p.resolve()!=p:raise ValueError("Private canonical file required")
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno());ls=p.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1 or stat.S_IMODE(st.st_mode)!=0o600 or not 0<st.st_size<=max_bytes or (st.st_dev,st.st_ino)!=(ls.st_dev,ls.st_ino):raise ValueError("Private exact file identity")
        b=f.read(max_bytes+1);after=os.fstat(f.fileno())
        if len(b)!=st.st_size or hashlib.sha256(b).hexdigest()!=sha or (st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise ValueError("Private exact file drift")
    return b
def admission(a):
    pin=APPROVED_SELECTION.get(a.arm)
    require(a.arm in SOURCES and isinstance(pin,dict) and set(pin)=={"terminal_sha256","best_sha256","identity","best_step","checkpoint_bytes","ledger"})
    require((a.terminal_sha256,a.artifact_sha256)==(pin["terminal_sha256"],pin["best_sha256"]) and all(isinstance(x,str) and SHA.fullmatch(x) for x in (pin["terminal_sha256"],pin["best_sha256"],pin["identity"])) and type(pin["best_step"]) is int and pin["best_step"]>0 and type(pin["checkpoint_bytes"]) is int and 0<pin["checkpoint_bytes"]<=128*1024**2)
    require(set(pin["ledger"])==LEDGER_KEYS and all(isinstance(x,str) and SHA.fullmatch(x) for x in pin["ledger"].values()) and pin["ledger"]["best_checkpoint_sha256"]==pin["best_sha256"])
    return pin

def read_val(data):
    from rtttl_gen.family_gate import real_training_family_count
    from rtttl_gen.rtttl import song_from_dict
    private_dir(data)
    # Stage only this subset. Neither train nor final test bytes required.
    require({p.name for p in data.iterdir()}=={"checksums.json","stats.json","manifest.jsonl","val.jsonl"})
    checks=json.loads(pinned_bytes(data/"checksums.json",CHECKSUMS,65536))
    require(set(checks)=={"stats.json","manifest.jsonl","val.jsonl","train.jsonl","audit.jsonl","tokenizer.json","test.jsonl"} and checks["stats.json"]==STATS and all(isinstance(x,str) and SHA.fullmatch(x) for x in checks.values()))
    stats=json.loads(pinned_bytes(data/"stats.json",STATS,65536))
    require(stats.get("schema")=="rtttl-v2-release-dataset-v1" and stats.get("fixture_only") is False and stats.get("release_dataset_eligible") is True and stats.get("leakage_checks_passed") is True and stats.get("independent_real_families")==143 and all((stats["split_counts"][k]["families"],stats["split_counts"][k]["events"])==pair for k,pair in (("train",(101,8985)),("val",(19,1850)),("test",(23,1939)))))
    manifest=[json.loads(x) for x in pinned_bytes(data/"manifest.jsonl",checks["manifest.jsonl"],1024**2).splitlines()]
    require(real_training_family_count(manifest,stats)==101 and not any(r.get("status")=="synthetic_retained" for r in manifest))
    expected={r["id"]:r for r in manifest if r.get("status")=="retained" and r.get("split")=="validation"}
    rows=[json.loads(x) for x in pinned_bytes(data/"val.jsonl",checks["val.jsonl"],1024**2).splitlines()]
    seen=set();songs=[]
    for row in rows:
        i=row.get("id");ref=expected.get(i);pro=row.get("provenance",{})
        require(ref is not None and i not in seen and row.get("family_id")==ref["family_id"] and row.get("source")==ref.get("source_id") and isinstance(row.get("source_sha256"),str) and SHA.fullmatch(row["source_sha256"]) and pro.get("normalized_id")==ref.get("normalized_id") and pro.get("synthetic") is False)
        seen.add(i);songs.append(song_from_dict(row["song"]))
    require(seen==set(expected) and len(songs)==19 and len({r["family_id"] for r in rows})==19 and sum(len(s.events) for s in songs)==1850)
    windows=sum(math.ceil(len(s.events)/CONTEXT_EVENTS) for s in songs)
    return songs,checks,stats,windows

def verify_selected(a,pin,checks,stats,config):
    from rtttl_gen.compound_training import _validate_pointer
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.compound_tokenizer import CompoundTokenizer
    private_dir(a.run);require(a.run.name.startswith("standard-"+a.arm+"-"))
    commit,tree=SOURCES[a.arm];_,config_sha,params,schema=CONFIGS[a.arm]
    t=json.loads(pinned_bytes(a.terminal,pin["terminal_sha256"],65536));ledger=pin["ledger"]
    require(t.get("status")=="verified-owned-standard-direct-segment-terminal" and t.get("arm")==a.arm and (t.get("source_commit"),t.get("source_tree"))==(commit,tree) and t.get("identity")==pin["identity"] and t.get("scope_absent") is True and t.get("cgroup_absent") is True and t.get("watchdog_breach") is False and type(t.get("global_swapout_delta")) is int and t["global_swapout_delta"]==0 and type(t.get("exit_status")) is int and t["exit_status"]==0 and t.get("prior_causal_fp16_smoke_sha256")==CAUSAL and isinstance(t.get("provisional_sha256"),str) and SHA.fullmatch(t["provisional_sha256"]) and re.fullmatch(r"rtttl-v2-standard-"+a.arm.lower()+r"-[a-z0-9-]+\.service",t.get("unit", "")) and re.fullmatch(r"[a-f0-9]{32}",t.get("invocation_id", "")) and t.get("ledger")==ledger)
    r=json.loads(pinned_bytes(a.run/"run.json",ledger["run_sha256"],65536));identity=digest(r)
    proof=dict(checksums_sha256=CHECKSUMS,verified={k:v for k,v in checks.items() if k!="test.jsonl"},unopened_test_sha256=checks["test.jsonl"],review_sha256=stats["review_sha256"],independent_real_families=143,independent_real_training_families=101)
    tok=EventTokenizer() if a.arm=="C" else CompoundTokenizer()
    require(identity==pin["identity"] and r.get("schema")==schema and r.get("arm")==a.arm and (r.get("source_commit"),r.get("source_tree"))==(commit,tree) and r.get("standard_config_sha256")==config_sha and r.get("config")==config and r.get("tokenizer")==tok.to_dict() and r.get("parameters")==params and r.get("checkpoint_io")==DIRECT_IO and r.get("corpus")==proof and (r.get("training_real_families"),r.get("training_original_events"),r.get("validation_real_families"),r.get("validation_original_events"))==(101,8985,19,1850) and r.get("release_authorized") is False and r.get("validation_only") is True and r.get("test_opened") is False and r.get("runtime",{}).get("torch")=="2.13.0+cu126" and r.get("runtime",{}).get("cuda")=="12.6" and r.get("runtime",{}).get("compute")==[7,5])
    status=json.loads(pinned_bytes(a.run/"status.json",ledger["status_sha256"],65536));plan=r["schedule"]
    step=status.get("step");epochs=status.get("completed_epochs");stale=status.get("stale_validations");upe=plan.get("updates_per_epoch");reason=status.get("stop_reason")
    require(set(plan)=={"updates_per_epoch","planned","epochs"} and type(upe) is int and upe>0 and plan["epochs"]==60==config["training"]["epochs"] and plan["planned"]==60*upe and status.get("schema")=="rtttl-standard-direct-training-segment-v1" and status.get("identity")==identity and status.get("arm")==a.arm and status.get("source_commit")==commit and status.get("status")=="complete" and status.get("planned")==plan["planned"] and status.get("guard_terminal_verified") is False and status.get("release_authorized") is False and status.get("test_opened") is False and status.get("actual_device")=="cuda:0" and status.get("checksums_sha256")==CHECKSUMS and status.get("stats_sha256")==STATS and type(step) is int and type(epochs) is int and type(stale) is int and 0<epochs<=60 and step==epochs*upe==t.get("step") and 0<=stale<=min(epochs-1,config["training"]["patience"]))
    require(complete_reason(reason,epochs,stale,config["training"]["patience"]))
    validation=json.loads(pinned_bytes(a.run/"validation-latest.json",ledger["validation_sha256"],65536))
    require(validation==status.get("validation_latest") and validation.get("step")==step and validation.get("epoch")==epochs and validation.get("metrics",{}).get("events")==1850 and finite(validation["metrics"].get("bits_per_event")) and finite(status.get("best_validation_bits_per_event")) and status["best_validation_bits_per_event"]<=validation["metrics"]["bits_per_event"])
    updates=[json.loads(x) for x in pinned_bytes(a.run/"updates.jsonl",ledger["updates_sha256"],16*1024**2).splitlines()]
    require(len(updates)==step and all(type(u.get("step")) is int and u["step"]==i+1 and type(u.get("epoch")) is int and u["epoch"]==i//upe and type(u.get("events")) is int and u["events"]>0 and all(finite(u.get(k)) for k in ("nll","gradient_norm","lr","seconds")) for i,u in enumerate(updates)) and sum(u["events"] for u in updates)==status.get("events_seen"))
    ix=json.loads(pinned_bytes(a.run/"state-index.json",ledger["index_sha256"],16384));require(set(ix)=={"best","latest"})
    for ptr in ix.values():_validate_pointer(ptr,identity)
    p=ix["best"];latest=ix["latest"]
    require(0<p["step"]==pin["best_step"]<=step and p["step"]%upe==0 and latest["step"]==step and p["sha256"]==pin["best_sha256"]==status.get("best_checkpoint_sha256")==ledger["best_checkpoint_sha256"] and latest["sha256"]==status.get("latest_checkpoint_sha256")==ledger["latest_checkpoint_sha256"])
    # Only best is opened/deserialized; latest remains a metadata reference.
    roster={"run.json","status.json","state-index.json","updates.jsonl","validation-latest.json","trainer.lock",p["file"],latest["file"]}
    require({q.name for q in a.run.iterdir()}==roster)
    return r,identity,p,t
def load_owned_state(path,pointer,identity,expected_bytes):
    import torch
    from rtttl_gen.compound_training import _owned_file
    from rtttl_gen.checkpoint_direct import DirectReader,hash_reader,owned_stat,MAX_STATE
    st=_owned_file(path)
    if not 0<st.st_size==expected_bytes<=MAX_STATE:raise ValueError("Checkpoint bound")
    with DirectReader(path) as f:
        if owned_stat(st)!=owned_stat(f.identity) or hash_reader(f)!=pointer["sha256"]:
            raise ValueError("Direct checkpoint digest drift")
        state=torch.load(f,map_location="cpu",weights_only=True)
        f.verify_unchanged()
    if state.get("identity")!=identity or state.get("step")!=pointer["step"] or type(state.get("events_seen")) is not int or state["events_seen"]<=0:raise ValueError("Exact checkpoint state mismatch")
    return state
def evaluate(a):
    mark("arguments");pin=admission(a)
    mark("source-identity");source=clean_source_commit(ROOT)
    mark("native-import")
    import torch
    from rtttl_gen.compound_training import run_lock,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    mark("native-device")
    require(torch.__version__=="2.13.0+cu126" and torch.version.cuda=="12.6" and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5) and "sm_75" in torch.cuda.get_arch_list())
    device=torch.device("cuda:0");memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    mark("output-admission");out=a.output
    require(out.is_absolute() and out.resolve()==out and not out.exists() and not any(out.is_relative_to(p) or p.is_relative_to(out) for p in (ROOT,a.data,a.run)))
    private_dir(out.parent)
    mark("validation-corpus");songs,checks,stats,windows=read_val(a.data)
    mark("configuration");name,cfg_sha,params,_=CONFIGS[a.arm];config_path=ROOT/"configs"/name
    require(sha_file(config_path)==cfg_sha);config=json.loads(config_path.read_text())
    mark("checkpoint-admission");private_dir(a.run)
    with run_lock(a.run):
        r,identity,p,t=verify_selected(a,pin,checks,stats,config)
        mark("checkpoint-load");state=load_owned_state(a.run/p["file"],p,identity,pin["checkpoint_bytes"])
        mark("model-load");rep="v1" if a.arm=="C" else "compound"
        model=TransformerLM(**config["model"]) if rep=="v1" else CompoundTransformer(**config["model"])
        model.load_state_dict(state["model"],strict=True);seen=state["events_seen"];del state
        require(model.parameter_count()==params)
        mark("evaluation-setup");model.to(device).eval();require(all(q.device.type=="cuda" and q.dtype==torch.float32 for q in model.parameters()))
        mark("scoring");torch.cuda.synchronize();start=time.monotonic();metrics=evaluate_matched(model,songs,representation=rep,device=device,batch_size=4);torch.cuda.synchronize()
        require((metrics["events"],metrics["endings"],metrics["windows"])==(1850,19,windows) and metrics.get("generated_output") is False and metrics.get("protocol_sha256")==PROTOCOL_SHA256 and metrics.get("release_authorized") is False)
        report=dict(schema=REPORT,arm=a.arm,source_commit=source,validation_sha256=checks["val.jsonl"],checksums_sha256=CHECKSUMS,stats_sha256=STATS,protocol_sha256=PROTOCOL_SHA256,metrics=metrics,parameters=params,precision="fp32",actual_device="cuda:0",runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,compute=[7,5]),gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=time.monotonic()-start,provenance=dict(training_source_commit=r["source_commit"],training_source_tree=r["source_tree"],terminal_sha256=pin["terminal_sha256"],artifact_sha256=p["sha256"],selection="best",selected_step=p["step"],selected_events_seen=seen,checkpoint_io=DIRECT_IO,validation_used_for_selection=True,independent_holdout=False),release_authorized=False,official_ranking=False,final_test_opened=False,generated_output=False,guard_terminal_verified=False)
        mark("result-write");out.mkdir(mode=0o700);_atomic_json(out/"matched-validation.json",report)
        print(json.dumps(dict(status="provisional-standard-validation",receipt_sha256=sha_file(out/"matched-validation.json"),release_authorized=False,guard_terminal_verified=False)))
class ClosedParser(argparse.ArgumentParser):
    def error(self,message):raise ValueError("argument admission failed")
def main():
    p=ClosedParser(description=__doc__);p.add_argument("--arm",choices=("A","C","D"),required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    for k in ("run","data","output","terminal"):p.add_argument("--"+k,type=Path)
    for k in ("terminal-sha256","artifact-sha256"):p.add_argument("--"+k)
    try:
        mark("arguments");a=p.parse_args()
        if a.plan:
            print(json.dumps(dict(status="plan-only",arm=a.arm,phase="validation",checkpoint_approved=a.arm in APPROVED_SELECTION,windows=None,events=1850,endings=19,actual_execution=False,external_guard_required=True,generated_output=False,release_authorized=False,final_test_opened=False)));return 0
        require(all((a.run,a.data,a.output,a.terminal)));evaluate(a);return 0
    except Exception as exc:return emit_withheld(PHASE,failure_category(exc))
if __name__=="__main__":sys.exit(main())
