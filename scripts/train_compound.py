#!/usr/bin/env python3
"""Explicit CUDA-only compound trainer. The external queue owns hardware watchdog."""
from pathlib import Path
import argparse
import json
import math
import os
import signal
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import digest,sha_file,clean_source_commit,SHA
from rtttl_gen.compound_tokenizer import CompoundTokenizer

def validated_config(c):
    if not isinstance(c,dict) or set(c)!={"schema","seed","model","training","minimum_real_families"} or c["schema"]!="rtttl-compound-job-v1":
        raise ValueError("Invalid exact compound job config")
    m,t=c["model"],c["training"]
    if set(m)!={"context_events","d_model","n_layers","n_heads","dropout"} or set(t)!={"device","precision","microbatch","accumulation","epochs","learning_rate","weight_decay","warmup_fraction","min_lr_ratio","gradient_clip","checkpoint_every","patience","min_delta","augment_semitones","control_dropout"}:
        raise ValueError("Unexpected compound job fields")
    if t["device"]!="cuda" or t["precision"] not in ("fp16","fp32"):raise ValueError("Explicit CUDA FP16/FP32 only")
    for k,lo,hi in (("microbatch",1,32),("accumulation",1,128),("epochs",1,60),("checkpoint_every",1,200),("patience",1,60),("augment_semitones",0,12)):
        if type(t[k]) is not int or not lo<=t[k]<=hi:raise ValueError("Invalid "+k)
    for k,lo,hi in (("learning_rate",1e-7,.01),("weight_decay",0.,1.),("warmup_fraction",0.,.1),("min_lr_ratio",0.,1.),("gradient_clip",.001,10.),("control_dropout",0.,1.),("min_delta",0.,1.)):
        if type(t[k]) not in (int,float) or not math.isfinite(t[k]) or not lo<=t[k]<=hi:raise ValueError("Invalid "+k)
    if type(c["seed"]) is not int or not 0<=c["seed"]<2**31 or type(c["minimum_real_families"]) is not int or c["minimum_real_families"]<3:
        raise ValueError("Invalid seed or real corpus threshold")
    if any(type(m[k]) is not int for k in ("context_events","d_model","n_layers","n_heads")) or not 2<=m["context_events"]<=512 or not 16<=m["d_model"]<=512 or not 1<=m["n_layers"]<=10 or not 1<=m["n_heads"]<=16 or m["d_model"]%m["n_heads"] or type(m["dropout"]) not in (int,float) or not 0<=m["dropout"]<1:
        raise ValueError("Invalid or oversized model shape")
    return c

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--checksums-sha256")
    p.add_argument("--run",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stop-after-steps",type=int)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    args=p.parse_args(argv)
    c=validated_config(json.loads(args.config.read_text()))
    if args.plan:
        print(json.dumps(dict(status="plan-only",config_sha256=digest(c),model=c["model"],device="cuda",corpus_required=True,training_started=False),indent=2));return 0
    if not all((args.data,args.checksums_sha256,args.run)) or args.stop_after_steps is not None and args.stop_after_steps<1:p.error("Explicit eligible corpus/checksum, private run, optional positive optimizer step bound required")
    # No implicit CPU fallback. Exact package rollout is the operator's reviewed
    # native stack; record actual versions and hardware in the run receipt.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_atomic_json,_read_json,_owned_file,train_core
    from rtttl_gen.compound_dataset import CompoundDataset
    from rtttl_gen.compound_model import CompoundTransformer
    if not torch.cuda.is_available():p.error("CUDA unavailable; no model or dataset opened")
    if not re.match(r"^2\.(?:[6-9]|[1-9]\d+)\.",torch.__version__):p.error("Reviewed newer torch weights-only path required")
    source=clean_source_commit(ROOT)
    run=args.run.absolute()
    if run.resolve().is_relative_to(ROOT):p.error("Use private run outside tracked source")
    train,val,proof=verified_corpus(args.data,args.checksums_sha256,c["minimum_real_families"])
    device=torch.device("cuda")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.manual_seed(c["seed"]);torch.cuda.manual_seed_all(c["seed"])
    train_data=CompoundDataset(train,c["model"]["context_events"],control_dropout=c["training"]["control_dropout"],seed=c["seed"],augment_semitones=c["training"]["augment_semitones"])
    val_data=CompoundDataset(val,c["model"]["context_events"])
    model=CompoundTransformer(**c["model"]).to(device)
    receipt=dict(schema="rtttl-compound-run-v1",source_commit=source,config=c,corpus=proof,tokenizer=CompoundTokenizer().to_dict(),
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,device_name=torch.cuda.get_device_name(0),compute=list(torch.cuda.get_device_capability(0))),parameters=model.parameter_count())
    identity=digest(receipt)
    run=_private_run(run,create=not args.resume)
    with run_lock(run):
        id_file=run/"run.json"
        if args.resume:
            _owned_file(id_file)
            if _read_json(id_file)!=receipt:raise ValueError("Run identity drift")
        else:_atomic_json(id_file,receipt)
        interrupted=False
        def request_stop(signum,frame):
            nonlocal interrupted
            interrupted=True
        previous={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            result=train_core(model=model,train=train_data,val=val_data,config=c,run=run,identity=identity,device=device,stop_after_steps=args.stop_after_steps,resume=args.resume,stop_requested=lambda:interrupted)
        finally:
            for sig,handler in previous.items():signal.signal(sig,handler)
        result.update(identity=identity,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),actual_device="cuda")
        _atomic_json(run/"status.json",result)
        print(json.dumps(result,indent=2))
    return 0
if __name__=="__main__":sys.exit(main())
