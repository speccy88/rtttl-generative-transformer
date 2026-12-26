#!/usr/bin/env python3
"""Private exploratory A/C/D likelihood-only validation; no generation or release."""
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
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import digest,sha_file,clean_source_commit,SHA
from rtttl_gen.matched_protocol import PROTOCOL_SHA256
from train_exploratory import CHECKSUMS,STATS,SCHEMA,STATUS_SCHEMA,CONFIGS
VAL="8c86909859a08245f03149da432f22f77db4e3c6dc2bb165cdf7f0126e920d5d"
BASE_COMMIT="0b327f313afb2dc5481d96b8cd4e36b249da98da"
BASE_REVISION="6b703647b135f1e857bf6e77b1d751cd3c137b23"
BASE_WEIGHTS="80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667"
BASE_TOKENIZER="0d294b28e14689544db7ab74f690e432f5dd02bb7dbcfc620b0f5937fe31252b"
BASE_CONFIG="2655cd771357e4d568c0191991f7aa2c5175c4863e5f5f182d7842aa845eda46"
CAUSAL="3ee558279b2a91405aece40c9d370acc2f2d2fd4559e6758a4b9ec4b12aa0d88"
REPORT="rtttl-exploratory-matched-validation-v1"
DIRECT_TRAINING_COMMIT="fdc3a06d663767d0d0d478f625fe2c0808b5e2fa"
DIRECT_TRAINING_TREE="226b304633c00739c5a5f0c9f2a8230140f926df"
DIRECT_IO="linux-odirect-sha256-v1"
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
def read_val(data):
    from rtttl_gen.family_gate import real_training_family_count
    from rtttl_gen.rtttl import song_from_dict
    private_dir(data)
    if (data/"test.jsonl").exists() or (data/"test.jsonl").is_symlink():raise ValueError("Heldout content must not be staged")
    checks=json.loads(pinned_bytes(data/"checksums.json",CHECKSUMS,65536))
    if checks.get("stats.json")!=STATS or checks.get("val.jsonl")!=VAL:raise ValueError("Exact selected validation identity")
    stats=json.loads(pinned_bytes(data/"stats.json",STATS,65536))
    if stats.get("fixture_only") is not True or stats.get("release_dataset_eligible") is not False or stats.get("leakage_checks_passed") is not True:raise ValueError("Nonqualifying validation only")
    manifest=[json.loads(x) for x in pinned_bytes(data/"manifest.jsonl",checks["manifest.jsonl"],1024**2).splitlines()]
    if real_training_family_count(manifest,stats)!=67 or any(r.get("status")=="synthetic_retained" for r in manifest):raise ValueError("Exact real family roster")
    expected={r["id"]:r for r in manifest if r.get("status")=="retained" and r.get("split")=="validation"}
    rows=[json.loads(x) for x in pinned_bytes(data/"val.jsonl",VAL,1024**2).splitlines()]
    seen=set();songs=[]
    for row in rows:
        i=row.get("id");ref=expected.get(i);pro=row.get("provenance",{})
        if not ref or i in seen or row.get("family_id")!=ref["family_id"] or row.get("source")!=ref.get("source_id") or pro.get("normalized_id")!=ref.get("normalized_id") or pro.get("synthetic") is not False:raise ValueError("Exact validation provenance mismatch")
        seen.add(i);songs.append(song_from_dict(row["song"]))
    if seen!=set(expected) or len(songs)!=12 or len({r["family_id"] for r in rows})!=12 or sum(len(s.events) for s in songs)!=1561 or sum(math.ceil(len(s.events)/127) for s in songs)!=17:raise ValueError("Matched original event roster mismatch")
    return songs
def verify_selected(a):
    """Metadata-only validation. No failed or provisional checkpoint accepted."""
    from rtttl_gen.compound_training import _validate_pointer
    if (a.training_commit,a.training_tree)!=(DIRECT_TRAINING_COMMIT,DIRECT_TRAINING_TREE):raise ValueError("Exact approved direct training source required")
    private_dir(a.run)
    t=json.loads(pinned_bytes(a.terminal,a.terminal_sha256,65536))
    if (t.get("status")!="verified-owned-exploratory-segment-terminal" or t.get("arm")!=a.arm or t.get("source_commit")!=a.training_commit or t.get("source_tree")!=a.training_tree or t.get("scope_absent") is not True or t.get("cgroup_absent") is not True or t.get("watchdog_breach") is not False or type(t.get("global_swapout_delta")) is not int or t["global_swapout_delta"]!=0 or type(t.get("exit_status")) is not int or t["exit_status"]!=0 or t.get("prior_causal_fp16_smoke_sha256")!=CAUSAL or not isinstance(t.get("provisional_sha256"),str) or not SHA.fullmatch(t["provisional_sha256"]) or not isinstance(t.get("unit"),str) or not re.fullmatch(r"rtttl-v2-exploratory-"+a.arm.lower()+r"-[a-z0-9-]+\.service",t["unit"]) or not isinstance(t.get("invocation_id"),str) or not re.fullmatch(r"[a-f0-9]{32}",t["invocation_id"])):raise ValueError("Independent clean exploratory terminal required")
    ledger=t.get("ledger")
    if not isinstance(ledger,dict) or set(ledger)!={"run_sha256","status_sha256","index_sha256","updates_sha256","validation_sha256","latest_checkpoint_sha256","best_checkpoint_sha256"}:raise ValueError("Terminal ledger mismatch")
    r=json.loads(pinned_bytes(a.run/"run.json",ledger["run_sha256"],65536));identity=digest(r)
    status=json.loads(pinned_bytes(a.run/"status.json",ledger["status_sha256"],65536))
    if r.get("schema")!=SCHEMA or r.get("checkpoint_io")!=DIRECT_IO or r.get("arm")!=a.arm or r.get("source_commit")!=a.training_commit or r.get("release_eligible") is not False or r.get("official_checkpoint_reuse_forbidden") is not True or r.get("test_opened") is not False or r.get("corpus",{}).get("checksums_sha256")!=CHECKSUMS or r.get("training_real_families")!=67 or r.get("training_original_events")!=7541 or r.get("validation_real_families")!=12 or r.get("validation_original_events")!=1561 or r.get("runtime",{}).get("torch")!="2.13.0+cu126" or r.get("runtime",{}).get("compute")!=[7,5]:raise ValueError("Exact nonrelease run identity mismatch")
    if status.get("schema")!=STATUS_SCHEMA or status.get("identity")!=identity or status.get("status") not in ("complete","cooperative-stop","pilot-stopped") or status.get("step")!=t.get("step") or t.get("identity")!=identity or status.get("release_eligible") is not False or status.get("guard_terminal_verified") is not False:raise ValueError("Exact clean selected status mismatch")
    index=json.loads(pinned_bytes(a.run/"state-index.json",ledger["index_sha256"],16384))
    if not isinstance(index,dict) or set(index)!={"latest","best"} or index["latest"] is None or index[a.selection] is None:raise ValueError("Selected pointer missing")
    for p in index.values():
        if p is not None:_validate_pointer(p,identity)
    p=index[a.selection]
    if p["step"]<1 or index["latest"]["step"]!=status["step"] or p["step"]>index["latest"]["step"] or p["sha256"]!=a.artifact_sha256 or p["sha256"]!=ledger[a.selection+"_checkpoint_sha256"] or index["latest"]["sha256"]!=status.get("latest_checkpoint_sha256"):raise ValueError("Independent selected checkpoint mismatch")
    return r,identity,p,t
def load_owned_state(path,pointer,identity):
    import torch
    from rtttl_gen.compound_training import _owned_file
    from rtttl_gen.checkpoint_direct import DirectReader,hash_reader,owned_stat,MAX_STATE
    st=_owned_file(path)
    if not 0<st.st_size<=MAX_STATE:raise ValueError("Checkpoint bound")
    with DirectReader(path) as f:
        if owned_stat(st)!=owned_stat(f.identity) or hash_reader(f)!=pointer["sha256"]:
            raise ValueError("Direct checkpoint digest drift")
        state=torch.load(f,map_location="cpu",weights_only=True)
        f.verify_unchanged()
    if state.get("identity")!=identity or state.get("step")!=pointer["step"] or type(state.get("events_seen")) is not int or state["events_seen"]<=0:raise ValueError("Exact checkpoint state mismatch")
    return state
def evaluate(a):
    import torch
    from rtttl_gen.compound_training import run_lock,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    if torch.__version__!="2.13.0+cu126" or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5) or "sm_75" not in torch.cuda.get_arch_list():raise ValueError("Exact reviewed CUDA required; no CPU fallback")
    source=clean_source_commit(ROOT);device=torch.device("cuda:0")
    memory,free=cuda_memory_identity(device)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    songs=read_val(a.data);out=a.output
    if not out.is_absolute() or out.resolve()!=out or out.exists() or out.is_relative_to(ROOT) or out.is_relative_to(a.data):raise ValueError("New private output required")
    private_dir(out.parent)
    def score(model,rep,provenance):
        model.to(device).eval()
        if not all(p.device.type=="cuda" and p.dtype==torch.float32 for p in model.parameters()):raise ValueError("FP32 native CUDA evaluation required")
        torch.cuda.synchronize();start=time.monotonic()
        metrics=evaluate_matched(model,songs,representation=rep,device=device,batch_size=4)
        torch.cuda.synchronize()
        if (metrics["events"],metrics["endings"],metrics["windows"])!=(1561,12,17) or metrics.get("generated_output") is not False:raise ValueError("Exact matched validation denominator")
        report=dict(schema=REPORT,arm=a.arm,source_commit=source,validation_sha256=VAL,checksums_sha256=CHECKSUMS,protocol_sha256=PROTOCOL_SHA256,metrics=metrics,parameters=model.parameter_count(),precision="fp32",actual_device="cuda:0",runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,compute=[7,5]),gpu_memory_identity=memory,free_gpu_bytes_before=free,seconds=time.monotonic()-start,provenance=provenance,release_authorized=False,official_ranking=False,final_test_opened=False,generated_output=False,guard_terminal_verified=False)
        out.mkdir(mode=0o700);_atomic_json(out/"matched-validation.json",report)
        print(json.dumps(dict(status="provisional-exploratory-validation",receipt_sha256=sha_file(out/"matched-validation.json"),release_authorized=False,guard_terminal_verified=False)))
    standard=json.loads((ROOT/"configs"/CONFIGS["C" if a.arm=="A" else a.arm]).read_text())
    if a.arm=="A":
        from safetensors.torch import load_model
        private_dir(a.model_dir)
        cfg=json.loads(pinned_bytes(a.model_dir/"config.json",BASE_CONFIG,4096))
        tok=json.loads(pinned_bytes(a.model_dir/"tokenizer.json",BASE_TOKENIZER,65536))
        if cfg!=standard["model"] or tok!=EventTokenizer().to_dict():raise ValueError("Exact V1 ABI")
        w=a.model_dir/"model.safetensors"
        if len(pinned_bytes(w,BASE_WEIGHTS,8042632))!=8042632:raise ValueError("V1 weights size")
        model=TransformerLM(**cfg);load_model(model,str(w),strict=True,device="cpu")
        if len(pinned_bytes(w,BASE_WEIGHTS,8042632))!=8042632 or model.parameter_count()!=2009472:raise ValueError("V1 artifact drift")
        score(model,"v1",dict(production_source_commit=BASE_COMMIT,artifact_revision=BASE_REVISION,weights_sha256=BASE_WEIGHTS,tokenizer_sha256=BASE_TOKENIZER,config_sha256=BASE_CONFIG,legacy_training_membership="unknown",independent_holdout=False))
    else:
        if out.is_relative_to(a.run):raise ValueError("Output must be separate from run")
        with run_lock(a.run):
            r,identity,p,t=verify_selected(a)
            config=r["config"];expected=json.loads(json.dumps(standard));expected["training"]["epochs"]=config["training"]["epochs"]
            if config!=expected or type(config["training"]["epochs"]) is not int or not 60<=config["training"]["epochs"]<=200:raise ValueError("Exact exploratory model/schedule config")
            state=load_owned_state(a.run/p["file"],p,identity)
            rep="v1" if a.arm=="C" else "compound"
            model=TransformerLM(**config["model"]) if rep=="v1" else CompoundTransformer(**config["model"])
            model.load_state_dict(state["model"],strict=True);seen=state["events_seen"];del state
            if model.parameter_count()!=({"C":2009472,"D":1970943}[a.arm]):raise ValueError("Exact parameter count")
            score(model,rep,dict(training_source_commit=a.training_commit,training_source_tree=a.training_tree,terminal_sha256=a.terminal_sha256,artifact_sha256=a.artifact_sha256,selection=a.selection,selected_step=p["step"],selected_events_seen=seen,checkpoint_io=DIRECT_IO,validation_used_for_selection=True,independent_holdout=False))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--arm",choices=("A","C","D"),required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    for k in ("data","output","run","terminal","model-dir"):p.add_argument("--"+k,type=Path)
    for k in ("terminal-sha256","artifact-sha256","training-commit","training-tree"):p.add_argument("--"+k)
    p.add_argument("--selection",choices=("best","latest"))
    a=p.parse_args()
    if a.plan:
        print(json.dumps(dict(status="plan-only",arm=a.arm,protocol_sha256=PROTOCOL_SHA256,validation_sha256=VAL,events=1561,endings=12,windows=17,generated_output=False,final_test_opened=False,external_guard_required=True,actual_dispatch=False,release_authorized=False)));return 0
    if not a.data or not a.output:p.error("Exact owned validation and output required")
    if a.arm=="A":
        if not a.model_dir or any((a.run,a.terminal,a.selection,a.terminal_sha256,a.artifact_sha256,a.training_commit,a.training_tree)):p.error("Exact local V1 artifact only")
    elif not all((a.run,a.terminal,a.selection,a.terminal_sha256,a.artifact_sha256,a.training_commit,a.training_tree)) or a.model_dir or (a.training_commit,a.training_tree)!=(DIRECT_TRAINING_COMMIT,DIRECT_TRAINING_TREE):p.error("Exact independent terminal and selected source/checkpoint required")
    try:evaluate(a)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError):
        print(json.dumps(dict(status="withheld",release_authorized=False,generated_output=False)));return 2
    return 0
if __name__=="__main__":sys.exit(main())
