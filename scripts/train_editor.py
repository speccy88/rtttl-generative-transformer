#!/usr/bin/env python3
"""Guard-supervised H pitch editor trainer. Plan does not access model/corpus."""
from pathlib import Path
import argparse
import json
import math
import os
import signal
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import digest,clean_source_commit,SHA
from prepare_athena_jobs import SM75_TORCH

def config(c):
    if not isinstance(c,dict) or set(c)!={"schema","seed","minimum_real_families","model","training"} or c["schema"]!="rtttl-editor-job-v1":
        raise ValueError("Exact editor config required")
    m=c["model"];t=c["training"]
    if m!={"context_events":256,"d_model":256,"n_layers":6,"n_heads":8,"dropout":.1} or type(c["seed"]) is not int or not 0<=c["seed"]<2**31 or type(c["minimum_real_families"]) is not int or c["minimum_real_families"]<100:
        raise ValueError("Exact editor architecture or 100 actual train families required")
    if set(t)!={"device","precision","microbatch","accumulation","epochs","learning_rate","weight_decay","gradient_clip","checkpoint_every","patience","clean_fraction"} or t["device"]!="cuda" or t["precision"] not in ("fp16","fp32"):raise ValueError("Explicit bounded CUDA-only editor training config")
    for k,lo,hi in (("microbatch",1,16),("accumulation",1,32),("epochs",1,60),("checkpoint_every",1,200),("patience",1,60)):
        if type(t[k]) is not int or not lo<=t[k]<=hi:raise ValueError("Invalid "+k)
    for k,lo,hi in (("learning_rate",1e-7,.01),("weight_decay",0.,1.),("gradient_clip",.001,10.),("clean_fraction",.05,.95)):
        if type(t[k]) not in (int,float) or not math.isfinite(t[k]) or not lo<=t[k]<=hi:raise ValueError("Invalid "+k)
    return c

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--config",required=True,type=Path)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    p.add_argument("--data",type=Path);p.add_argument("--checksums-sha256");p.add_argument("--run",type=Path);p.add_argument("--resume",action="store_true");p.add_argument("--stop-after-steps",type=int)
    a=p.parse_args();c=config(json.loads(a.config.read_text()))
    if a.plan:
        print(json.dumps(dict(status="plan-only",arm="H",config_sha256=digest(c),parameters=4900144,external_guard_required=True,native_fp16_proof_required=c["training"]["precision"]=="fp16",training_started=False,acoustic_accuracy=None)));return 0
    if not a.data or not a.run or not isinstance(a.checksums_sha256,str) or not SHA.fullmatch(a.checksums_sha256) or a.stop_after_steps is not None and a.stop_after_steps<1:
        p.error("Exact reviewed private corpus/run/hash and optional positive step bound")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    if torch.__version__!=SM75_TORCH or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5):
        p.error("Exact reviewed native CUDA stack required; no fallback")
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_atomic_json,_owned_file,_read_json
    from rtttl_gen.compound_editor import BidirectionalEditor,EditorDataset
    from rtttl_gen.editor_training import editor_train_core,VALIDATION_SHA,pitched_real_training_families
    source=clean_source_commit(ROOT);run=a.run.absolute()
    if run.resolve().is_relative_to(ROOT):p.error("Private run outside tracked source required")
    train,val,proof=verified_corpus(a.data,a.checksums_sha256,c["minimum_real_families"])
    pitched_families=pitched_real_training_families(a.data,proof,train)
    if pitched_families<c["minimum_real_families"]:raise ValueError("Insufficient genuine pitched TRAINING families for editor")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(c["seed"]);torch.cuda.manual_seed_all(c["seed"])
    model=BidirectionalEditor(**c["model"]).to("cuda")
    if model.parameter_count()!=4900144:raise ValueError("Exact editor parameter count drift")
    td=EditorDataset(train,context_events=c["model"]["context_events"],seed=c["seed"],clean_fraction=c["training"]["clean_fraction"])
    receipt=dict(schema="rtttl-editor-run-v1",arm="H",source_commit=source,config=c,corpus=proof,validation_protocol_sha256=VALIDATION_SHA,
        parameters=model.parameter_count(),independent_real_pitched_training_families=pitched_families,train_pitched_songs=len(td),train_excluded_all_rest_songs=len(train)-len(td),
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,device_name=torch.cuda.get_device_name(0),compute=[7,5]))
    identity=digest(receipt);run=_private_run(run,create=not a.resume)
    with run_lock(run):
        f=run/"run.json"
        if a.resume:
            _owned_file(f)
            if _read_json(f)!=receipt:raise ValueError("Editor run identity drift")
        else:_atomic_json(f,receipt)
        interrupted=False
        def stop(signum,frame):
            nonlocal interrupted
            interrupted=True
        prev={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            r=editor_train_core(model=model,train=td,val=val,config=c,run=run,identity=identity,device=torch.device("cuda"),stop_after_steps=a.stop_after_steps,resume=a.resume,stop_requested=lambda:interrupted)
        finally:
            for sig,handler in prev.items():signal.signal(sig,handler)
        r.update(identity=identity,actual_device="cuda",peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),guard_terminal_verified=False,acoustic_accuracy=None,final_test_opened=False)
        _atomic_json(run/"status.json",r);print(json.dumps(r,indent=2))
    return 0
if __name__=="__main__":sys.exit(main())
