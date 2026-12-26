#!/usr/bin/env python3
"""Private nonqualifying checkpointed exploration. No official release or test access."""
from pathlib import Path
import argparse
import copy
import json
import math
import os
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import clean_source_commit,sha_file,digest,SHA
CHECKSUMS="e45a1d323bfb6aab97095a585f06adfb5208ba15fa68ad8c3752f1cee3c702c8"
STATS="e0ee5778987fec288dcbb432d6f69771d538342d85e2d0eca2735661ba37cc42"
CONFIGS={"C":"v1_release_job_2m.json","D":"compound_job_2m.json"}
SCHEMA="rtttl-exploratory-training-run-v1"
STATUS_SCHEMA="rtttl-exploratory-training-segment-v1"
def exploratory_config(config,window_count):
    """Use standard 60-epoch plan when feasible; explicitly extend only tiny corpus."""
    if type(window_count) is not int or window_count<=0:raise ValueError("Exact positive dataset window count")
    t=config["training"];updates=math.ceil(math.ceil(window_count/t["microbatch"])/t["accumulation"])
    ordinary=updates*t["epochs"]
    epochs=max(t["epochs"],math.ceil(200/updates))
    if epochs>200:raise ValueError("Exploratory epoch ceiling")
    c=copy.deepcopy(config);c["training"]["epochs"]=epochs
    return c,dict(updates_per_epoch=updates,standard_planned=ordinary,planned=epochs*updates,exploratory_epochs=epochs,standard_epochs=t["epochs"])
def verify_resume(run,receipt,status_sha,checkpoint_sha):
    """Owned state/index attestations; actual independent terminal checked by outer."""
    from rtttl_gen.compound_training import _owned_file,_read_json,_validate_pointer
    from rtttl_gen.checkpoint_direct import sha256_owned
    if not all(isinstance(x,str) and SHA.fullmatch(x) for x in (status_sha,checkpoint_sha)):raise ValueError("Exact prior segment and checkpoint pins required")
    f=run/"run.json";_owned_file(f)
    if _read_json(f)!=receipt:raise ValueError("Exploratory run identity drift")
    status_path=run/"status.json";_owned_file(status_path)
    if sha_file(status_path)!=status_sha:raise ValueError("Prior segment digest drift")
    status=_read_json(status_path);identity=digest(receipt)
    if (status.get("schema")!=STATUS_SCHEMA or status.get("identity")!=identity or status.get("status") not in ("cooperative-stop","pilot-stopped")
        or status.get("release_eligible") is not False or status.get("guard_terminal_verified") is not False
        or type(status.get("step")) is not int or status["step"]<0):raise ValueError("Prior exploratory segment not resumable")
    index_path=run/"state-index.json";_owned_file(index_path);index=_read_json(index_path)
    if not isinstance(index,dict) or set(index)!={"latest","best"}:raise ValueError("Checkpoint index malformed")
    for p in index.values():
        if p is not None:
            _validate_pointer(p,identity);f=run/p["file"];_owned_file(f)
            if sha256_owned(f)!=p["sha256"]:raise ValueError("Checkpoint content drift")
    if index["latest"]["sha256"]!=checkpoint_sha or index["latest"]["step"]!=status["step"] or status.get("latest_checkpoint_sha256")!=checkpoint_sha:
        raise ValueError("Prior checkpoint pointer drift")
    return status["step"]
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("C","D"),required=True);p.add_argument("--data",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--checksums-sha256");p.add_argument("--stats-sha256")
    p.add_argument("--resume",action="store_true");p.add_argument("--prior-status-sha256");p.add_argument("--prior-checkpoint-sha256")
    p.add_argument("--segment-updates",type=int,default=200)
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--plan",action="store_true");m.add_argument("--execute",action="store_true")
    a=p.parse_args(argv);cpath=ROOT/"configs"/CONFIGS[a.arm];standard=json.loads(cpath.read_text())
    if standard["minimum_real_families"]!=100 or standard["training"]["device"]!="cuda" or standard["training"]["precision"]!="fp16" or not 1<=a.segment_updates<=200:p.error("Exact standard architecture and bounded exploratory updates required")
    if a.resume != bool(a.prior_status_sha256 and a.prior_checkpoint_sha256) or not a.resume and (a.prior_status_sha256 or a.prior_checkpoint_sha256):p.error("Explicit paired prior status/checkpoint pins required for resume only")
    if a.plan:
        print(json.dumps(dict(schema=SCHEMA,status="plan-only",arm=a.arm,standard_config_sha256=sha_file(cpath),checksums_sha256=CHECKSUMS,stats_sha256=STATS,minimum_real_training_families=60,standard_release_minimum_real_training_families=100,segment_update_limit=a.segment_updates,calendar_limit_seconds=110,release_eligible=False,validation_only=True,private_checkpoint=True,checkpoint_io="linux-odirect-sha256-v1",actual_dispatch=False)));return 0
    if not all((a.data,a.run)) or a.checksums_sha256!=CHECKSUMS or a.stats_sha256!=STATS:p.error("Exact nonqualifying corpus and private run required")
    run=a.run.absolute()
    if run.resolve()!=run or run.is_relative_to(ROOT) or not run.name.startswith("exploratory-"+a.arm+"-") or run.exists()!=a.resume:p.error("Distinct private exploratory namespace required")
    started=time.monotonic();os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    if torch.__version__!="2.13.0+cu126" or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5) or "sm_75" not in torch.cuda.get_arch_list():p.error("Exact reviewed SM75 CUDA required; no CPU fallback")
    source=clean_source_commit(ROOT)
    from rtttl_gen.checkpoint_direct import sha256_owned
    from rtttl_gen.compound_training import verified_resource_pilot_corpus,_private_run,run_lock,_atomic_json,_read_json,_owned_file,_validate_pointer,train_core
    if sha_file(a.data/"stats.json")!=STATS:p.error("Exact nonqualifying stats drift")
    train,val,proof=verified_resource_pilot_corpus(a.data,CHECKSUMS)
    if proof["independent_real_training_families"]!=67 or sum(len(s.events) for s in train)!=7541 or len(val)!=12 or sum(len(s.events) for s in val)!=1561:p.error("Exact reviewed pilot375 train/validation roster required")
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
    config,schedule=exploratory_config(standard,len(td))
    receipt=dict(schema=SCHEMA,arm=a.arm,source_commit=source,standard_config_sha256=sha_file(cpath),checkpoint_io="linux-odirect-sha256-v1",config=config,schedule=schedule,corpus=proof,training_real_families=67,training_original_events=7541,validation_real_families=12,validation_original_events=1561,release_eligible=False,official_checkpoint_reuse_forbidden=True,validation_only=True,test_opened=False,parameters=model.parameter_count(),runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,compute=list(torch.cuda.get_device_capability(0))))
    run=_private_run(run,create=not a.resume)
    with run_lock(run):
        initial=verify_resume(run,receipt,a.prior_status_sha256,a.prior_checkpoint_sha256) if a.resume else 0
        if not a.resume:_atomic_json(run/"run.json",receipt)
        interrupted=False
        def stop(*_):
            nonlocal interrupted
            interrupted=True
        prev={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            result=train_core(model=model,train=td,val=vd,config=config,run=run,identity=digest(receipt),device=device,stop_after_steps=a.segment_updates,resume=a.resume,stop_requested=lambda:interrupted or time.monotonic()-started>=110,direct_checkpoint_io=True,**kwargs)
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
        if latest["step"]!=result["step"] or not initial<=result["step"]<=initial+a.segment_updates:raise ValueError("Exploratory committed update drift")
        vpath=run/"validation-latest.json";v=None
        if vpath.exists():
            _owned_file(vpath);v=_read_json(vpath)
        result.update(schema=STATUS_SCHEMA,arm=a.arm,source_commit=source,identity=identity,checksums_sha256=CHECKSUMS,stats_sha256=STATS,actual_device="cuda:0",gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),end_to_end_seconds=time.monotonic()-started,initial_committed_step=initial,updates_this_segment=result["step"]-initial,latest_checkpoint_sha256=latest["sha256"],best_checkpoint_sha256=best["sha256"] if best else None,validation_latest=v,release_eligible=False,official_checkpoint_reuse_forbidden=True,test_opened=False,guard_terminal_verified=False)
        _atomic_json(run/"status.json",result);print(json.dumps(result,allow_nan=False))
    return 0
if __name__=="__main__":sys.exit(main())
