#!/usr/bin/env python3
"""Reviewed standard C/D native bounded training; validation only, no release or test access."""
from pathlib import Path
import argparse
import hashlib
import stat
import subprocess
import json
import math
import os
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import clean_source_commit,sha_file,digest,SHA
# Independently reviewed normal release builder corpus, 101 real TRAIN families.
# No final test bytes are staged, and only C is admitted by this source revision.
APPROVED_DATASET=("73771b0369cf0c34f1740848a51ef519c4462ff417f7a1a398a693e9a57727ff","486238680eb3a46772bd397dbb0958faf10c14bb78d0a1bf1204c9fad005908c")
APPROVED_ARM="C"
CONFIGS={"C":"v1_release_job_2m.json","D":"compound_job_2m.json"}
RUN_SCHEMAS={"C":"rtttl-v1-release-run-v1","D":"rtttl-compound-run-v1"}
STATUS_SCHEMA="rtttl-standard-direct-training-segment-v1"
DIRECT_IO="linux-odirect-sha256-v1"
CAUSAL="3ee558279b2a91405aece40c9d370acc2f2d2fd4559e6758a4b9ec4b12aa0d88"
def standard_schedule(config,window_count):
    if type(window_count) is not int or window_count<=0 or config["minimum_real_families"]!=100 or config["training"]["epochs"]!=60:raise ValueError("Exact standard schedule required")
    t=config["training"];updates=math.ceil(math.ceil(window_count/t["microbatch"])/t["accumulation"])
    return dict(updates_per_epoch=updates,planned=updates*t["epochs"],epochs=t["epochs"])
def owned_bytes(path,expected,max_bytes):
    if not isinstance(expected,str) or not SHA.fullmatch(expected):raise ValueError("Exact digest pin")
    path=Path(path)
    if not path.is_absolute() or path.resolve()!=path:raise ValueError("Canonical file")
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno());ls=path.lstat()
        def key(s):return (s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1 or stat.S_IMODE(st.st_mode)!=0o600 or not 0<st.st_size<=max_bytes or key(st)!=key(ls):raise ValueError("Exact owned file")
        raw=f.read(max_bytes+1)
        if len(raw)!=st.st_size or hashlib.sha256(raw).hexdigest()!=expected or key(os.fstat(f.fileno()))!=key(st) or key(path.lstat())!=key(st):raise ValueError("Exact owned file drift")
    return raw
def private_dir(path):
    path=Path(path);st=path.lstat()
    if not path.is_absolute() or path.resolve()!=path or not stat.S_ISDIR(st.st_mode) or st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o700:raise ValueError("Exact private directory")
def verify_training_data(data,checksums_sha,stats_sha):
    private_dir(data)
    expected={"train.jsonl","val.jsonl","tokenizer.json","manifest.jsonl","audit.jsonl","stats.json","checksums.json"}
    if {p.name for p in data.iterdir()}!=expected:raise ValueError("Exact train/validation-only archive, test must not be staged")
    checks=json.loads(owned_bytes(data/"checksums.json",checksums_sha,65536))
    if not isinstance(checks,dict) or set(checks)!=expected-{"checksums.json"}|{"test.jsonl"} or checks.get("stats.json")!=stats_sha:raise ValueError("Exact manifest/checksum scope")
    for name in expected-{"checksums.json"}:owned_bytes(data/name,checks[name],16*1024**2)
    stats=json.loads(owned_bytes(data/"stats.json",stats_sha,1024**2))
    manifest=[json.loads(x) for x in owned_bytes(data/"manifest.jsonl",checks["manifest.jsonl"],16*1024**2).splitlines()]
    from rtttl_gen.family_gate import real_training_family_count
    count=real_training_family_count(manifest,stats)
    if stats.get("schema")!="rtttl-v2-release-dataset-v1" or stats.get("fixture_only") is not False or stats.get("release_dataset_eligible") is not True or stats.get("leakage_checks_passed") is not True or count<100:raise ValueError("Exact release-eligible >=100 independent real TRAINING families required")
    return stats,count
def verify_resume(run,receipt,terminal_path,terminal_sha,status_sha,index_sha,checkpoint_sha):
    """Require exact external clean terminal as well as owned direct state."""
    from rtttl_gen.compound_training import _validate_pointer
    from rtttl_gen.checkpoint_direct import sha256_owned
    t=json.loads(owned_bytes(terminal_path,terminal_sha,65536));identity=digest(receipt)
    if t.get("status")!="verified-owned-standard-direct-segment-terminal" or t.get("arm")!=receipt["arm"] or t.get("source_commit")!=receipt["source_commit"] or t.get("source_tree")!=receipt["source_tree"] or t.get("identity")!=identity or t.get("scope_absent") is not True or t.get("cgroup_absent") is not True or t.get("watchdog_breach") is not False or type(t.get("global_swapout_delta")) is not int or t["global_swapout_delta"]!=0 or type(t.get("exit_status")) is not int or t["exit_status"]!=0 or t.get("prior_causal_fp16_smoke_sha256")!=CAUSAL or not isinstance(t.get("provisional_sha256"),str) or not SHA.fullmatch(t["provisional_sha256"]) or not isinstance(t.get("unit"),str) or not __import__("re").fullmatch(r"rtttl-v2-standard-"+receipt["arm"].lower()+r"-[a-z0-9-]+\.service",t["unit"]) or not isinstance(t.get("invocation_id"),str) or not __import__("re").fullmatch(r"[a-f0-9]{32}",t["invocation_id"]):raise ValueError("Independent clean standard segment terminal required")
    ledger=t.get("ledger")
    if not isinstance(ledger,dict) or set(ledger)!={"run_sha256","status_sha256","index_sha256","updates_sha256","validation_sha256","latest_checkpoint_sha256","best_checkpoint_sha256"} or (ledger["status_sha256"],ledger["index_sha256"],ledger["latest_checkpoint_sha256"])!=(status_sha,index_sha,checkpoint_sha):raise ValueError("Prior exact terminal ledger")
    if json.loads(owned_bytes(run/"run.json",ledger["run_sha256"],65536))!=receipt:raise ValueError("Standard run identity drift")
    status=json.loads(owned_bytes(run/"status.json",status_sha,65536))
    if status.get("schema")!=STATUS_SCHEMA or status.get("identity")!=identity or status.get("status") not in ("cooperative-stop","pilot-stopped") or status.get("release_authorized") is not False or status.get("guard_terminal_verified") is not False or type(status.get("step")) is not int or not 0<=status["step"]==t.get("step")<status.get("planned",0):raise ValueError("Prior standard segment not resumable")
    index=json.loads(owned_bytes(run/"state-index.json",index_sha,16384))
    if not isinstance(index,dict) or set(index)!={"latest","best"} or index["latest"] is None:raise ValueError("Checkpoint index malformed")
    expected={"run.json","status.json","state-index.json","trainer.lock"}
    for k,p in index.items():
        if p is not None:
            _validate_pointer(p,identity);expected.add(p["file"])
            if sha256_owned(run/p["file"])!=p["sha256"] or ledger[k+"_checkpoint_sha256"]!=p["sha256"]:raise ValueError("Checkpoint content drift")
        elif ledger[k+"_checkpoint_sha256"] is not None:raise ValueError("Checkpoint ledger drift")
    if index["latest"]["sha256"]!=checkpoint_sha or index["latest"]["step"]!=status["step"] or status.get("latest_checkpoint_sha256")!=checkpoint_sha:raise ValueError("Prior checkpoint pointer drift")
    if ledger["updates_sha256"] is not None:expected.add("updates.jsonl");owned_bytes(run/"updates.jsonl",ledger["updates_sha256"],16*1024**2)
    elif status["step"]:raise ValueError("Missing update ledger")
    if ledger["validation_sha256"] is not None:expected.add("validation-latest.json");owned_bytes(run/"validation-latest.json",ledger["validation_sha256"],65536)
    if {p.name for p in run.iterdir()}!=expected:raise ValueError("Run roster drift")
    return status["step"]
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("C","D"),required=True);p.add_argument("--data",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--checksums-sha256");p.add_argument("--stats-sha256")
    p.add_argument("--resume",action="store_true");p.add_argument("--prior-status-sha256");p.add_argument("--prior-index-sha256");p.add_argument("--prior-checkpoint-sha256");p.add_argument("--prior-terminal",type=Path);p.add_argument("--prior-terminal-sha256")
    p.add_argument("--segment-updates",type=int,default=200)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--plan",action="store_true");m.add_argument("--execute",action="store_true")
    a=p.parse_args(argv);cpath=ROOT/"configs"/CONFIGS[a.arm];standard=json.loads(cpath.read_text())
    if standard["minimum_real_families"]!=100 or standard["training"]["device"]!="cuda" or standard["training"]["precision"]!="fp16" or not 1<=a.segment_updates<=200:p.error("Exact standard architecture and bounded standard updates required")
    prior=(a.prior_terminal,a.prior_terminal_sha256,a.prior_status_sha256,a.prior_index_sha256,a.prior_checkpoint_sha256)
    if (a.resume and not all(prior)) or (not a.resume and any(prior)):p.error("Exact prior clean terminal, status, index and checkpoint pins for resume only")
    if a.plan:
        print(json.dumps(dict(status="plan-only",arm=a.arm,standard_config_sha256=sha_file(cpath),dataset_approved=APPROVED_DATASET is not None and a.arm==APPROVED_ARM,minimum_real_training_families=100,standard_epochs=60,segment_update_limit=a.segment_updates,calendar_limit_seconds=110,release_authorized=False,validation_only=True,private_checkpoint=True,checkpoint_io=DIRECT_IO,actual_dispatch=False)));return 0
    if APPROVED_DATASET is None or a.arm!=APPROVED_ARM or not all((a.data,a.run)) or (a.checksums_sha256,a.stats_sha256)!=APPROVED_DATASET:p.error("Exact independently approved standard corpus required")
    run=a.run.absolute()
    if run.resolve()!=run or run.is_relative_to(ROOT) or not run.name.startswith("standard-"+a.arm+"-") or run.exists()!=a.resume:p.error("Distinct private standard namespace required")
    started=time.monotonic();os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    if torch.__version__!="2.13.0+cu126" or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5) or "sm_75" not in torch.cuda.get_arch_list():p.error("Exact reviewed SM75 CUDA required; no CPU fallback")
    source=clean_source_commit(ROOT);tree=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD^{tree}"],text=True,timeout=10).strip()
    from rtttl_gen.checkpoint_direct import sha256_owned
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_atomic_json,_read_json,_owned_file,_validate_pointer,train_core
    stats,count=verify_training_data(a.data,a.checksums_sha256,a.stats_sha256)
    if count!=101 or stats["independent_real_families"]!=143 or any((stats["split_counts"][k]["families"],stats["split_counts"][k]["events"])!=pair for k,pair in (("train",(101,8985)),("val",(19,1850)),("test",(23,1939)))):raise ValueError("Exact reviewed standard C corpus summarized roster required")
    train,val,proof=verified_corpus(a.data,a.checksums_sha256,100)
    if proof["independent_real_training_families"]!=count:raise ValueError("Training family count drift")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    seed=standard["seed"];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    device=torch.device("cuda:0");memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    kwargs={}
    if a.arm=="C":
        from rtttl_gen.v1_release_training import V1ReleaseDataset,collate_v1_release,v1_release_loss,v1_group_counts,v1_release_validate
        from rtttl_gen.transformer import TransformerLM
        td=V1ReleaseDataset(train,256,standard["training"]["augment_semitones"],seed);vd=V1ReleaseDataset(val,256);model=TransformerLM(**standard["model"]).to(device)
        kwargs=dict(loss_fn=v1_release_loss,collate_fn=collate_v1_release,group_counts_fn=v1_group_counts,validation_fn=v1_release_validate)
    else:
        from rtttl_gen.compound_dataset import CompoundDataset
        from rtttl_gen.compound_model import CompoundTransformer
        td=CompoundDataset(train,standard["model"]["context_events"],control_dropout=standard["training"]["control_dropout"],seed=seed,augment_semitones=standard["training"]["augment_semitones"]);vd=CompoundDataset(val,standard["model"]["context_events"]);model=CompoundTransformer(**standard["model"]).to(device)
    config=standard;schedule=standard_schedule(standard,len(td))
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.compound_tokenizer import CompoundTokenizer
    tok=EventTokenizer() if a.arm=="C" else CompoundTokenizer()
    receipt=dict(schema=RUN_SCHEMAS[a.arm],arm=a.arm,source_commit=source,source_tree=tree,standard_config_sha256=sha_file(cpath),checkpoint_io=DIRECT_IO,config=config,schedule=schedule,corpus=proof,tokenizer=tok.to_dict(),training_real_families=count,training_original_events=sum(len(x.events) for x in train),validation_real_families=stats["split_counts"]["val"]["families"],validation_original_events=sum(len(x.events) for x in val),release_authorized=False,validation_only=True,test_opened=False,parameters=model.parameter_count(),runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,device_name=torch.cuda.get_device_name(0),compute=list(torch.cuda.get_device_capability(0))))
    run=_private_run(run,create=not a.resume)
    with run_lock(run):
        initial=verify_resume(run,receipt,a.prior_terminal,a.prior_terminal_sha256,a.prior_status_sha256,a.prior_index_sha256,a.prior_checkpoint_sha256) if a.resume else 0
        if not a.resume:_atomic_json(run/"run.json",receipt)
        interrupted=False
        def stop(*_):
            nonlocal interrupted
            interrupted=True
        prev={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            result=train_core(model=model,train=td,val=vd,config=config,run=run,identity=digest(receipt),device=device,stop_after_steps=a.segment_updates,resume=a.resume,stop_requested=lambda:interrupted or time.monotonic()-started>=110,direct_checkpoint_io=True,record_standard_progress=True,**kwargs)
        finally:
            for sig,handler in prev.items():signal.signal(sig,handler)
        index_path=run/"state-index.json";_owned_file(index_path);index=_read_json(index_path)
        if not isinstance(index,dict) or set(index)!={"latest","best"}:raise ValueError("Checkpoint index malformed")
        identity=digest(receipt)
        for ptr in index.values():
            if ptr is not None:
                _validate_pointer(ptr,identity);f=run/ptr["file"];_owned_file(f)
                if sha256_owned(f)!=ptr["sha256"]:raise ValueError("Checkpoint digest mismatch")
        latest=index["latest"];best=index["best"]
        if latest["step"]!=result["step"] or not initial<=result["step"]<=initial+a.segment_updates:raise ValueError("Standard committed update drift")
        vpath=run/"validation-latest.json";v=None
        if vpath.exists():
            _owned_file(vpath);v=_read_json(vpath)
        result.update(schema=STATUS_SCHEMA,arm=a.arm,source_commit=source,identity=identity,checksums_sha256=a.checksums_sha256,stats_sha256=a.stats_sha256,actual_device="cuda:0",gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),end_to_end_seconds=time.monotonic()-started,initial_committed_step=initial,updates_this_segment=result["step"]-initial,latest_checkpoint_sha256=latest["sha256"],best_checkpoint_sha256=best["sha256"] if best else None,validation_latest=v,release_authorized=False,test_opened=False,guard_terminal_verified=False)
        _atomic_json(run/"status.json",result);print(json.dumps(result,allow_nan=False))
    return 0
if __name__=="__main__":sys.exit(main())
