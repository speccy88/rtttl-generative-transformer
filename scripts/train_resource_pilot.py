#!/usr/bin/env python3
"""Explicit nonqualifying real-only C/D pilot, guarded CUDA only; no saved weights."""
from pathlib import Path
import argparse
import json
import os
import signal
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import clean_source_commit,sha_file,digest
CHECKSUMS="ee0d670b5ecee2bf10a4c896e9d82d7c5bafd3cb3c7897bd712d87e8aa35b1c6"
STATS="9e1182bf21745754716bcd543c851d9ea40e303ce88fef8e5a57f4bf42f5809b"
CONFIGS={"C":"v1_release_job_2m.json","D":"compound_job_2m.json"}
SCHEMA="rtttl-nonqualifying-resource-pilot-v1"
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("C","D"),required=True)
    p.add_argument("--data",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--checksums-sha256");p.add_argument("--stats-sha256")
    m=p.add_mutually_exclusive_group(required=True);m.add_argument("--plan",action="store_true");m.add_argument("--execute",action="store_true")
    a=p.parse_args(argv)
    cpath=ROOT/"configs"/CONFIGS[a.arm];c=json.loads(cpath.read_text())
    if c["minimum_real_families"]!=100 or c["training"]["device"]!="cuda" or c["training"]["precision"]!="fp16":p.error("Exact standard configuration required")
    if a.plan:
        print(json.dumps(dict(schema=SCHEMA,status="plan-only",arm=a.arm,config_sha256=sha_file(cpath),checksums_sha256=CHECKSUMS,stats_sha256=STATS,minimum_real_training_families=60,standard_release_minimum_real_training_families=100,update_limit=200,calendar_limit_seconds=110,release_eligible=False,quality_evaluated=False,weights_retained=False,actual_dispatch=False)));return 0
    if not all((a.data,a.run)) or a.checksums_sha256!=CHECKSUMS or a.stats_sha256!=STATS:p.error("Exact nonqualifying corpus and private run required")
    run=a.run.absolute()
    if run.resolve()!=run or run.is_relative_to(ROOT) or not run.name.startswith("resource-pilot-"+a.arm+"-") or run.exists():p.error("Fresh distinct private resource-only namespace required")
    started=time.monotonic()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    if torch.__version__!="2.13.0+cu126" or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5) or "sm_75" not in torch.cuda.get_arch_list():p.error("Exact reviewed SM75 CUDA required; no CPU fallback")
    source=clean_source_commit(ROOT)
    from rtttl_gen.compound_training import verified_resource_pilot_corpus,_private_run,run_lock,_atomic_json,train_core
    if sha_file(a.data/"stats.json")!=STATS:p.error("Exact nonqualifying stats drift")
    train,val,proof=verified_resource_pilot_corpus(a.data,CHECKSUMS)
    # Validation is identity-checked but never scored or used to select weights.
    del val
    if proof["independent_real_training_families"]!=63 or sum(len(s.events) for s in train)!=7387:p.error("Exact reviewed pilot371 real training family count required")
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    seed=c["seed"];torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    device=torch.device("cuda:0");memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    kwargs={}
    if a.arm=="C":
        from rtttl_gen.v1_release_training import V1ReleaseDataset,collate_v1_release,v1_release_loss,v1_group_counts
        from rtttl_gen.transformer import TransformerLM
        td=V1ReleaseDataset(train,256,c["training"]["augment_semitones"],seed);model=TransformerLM(**c["model"]).to(device)
        kwargs=dict(loss_fn=v1_release_loss,collate_fn=collate_v1_release,group_counts_fn=v1_group_counts)
    else:
        from rtttl_gen.compound_dataset import CompoundDataset
        from rtttl_gen.compound_model import CompoundTransformer
        td=CompoundDataset(train,c["model"]["context_events"],control_dropout=c["training"]["control_dropout"],seed=seed,augment_semitones=c["training"]["augment_semitones"]);model=CompoundTransformer(**c["model"]).to(device)
    receipt=dict(schema=SCHEMA,arm=a.arm,source_commit=source,config_sha256=sha_file(cpath),corpus=proof,config=c,training_real_families=63,training_original_events=7387,release_eligible=False,quality_evaluated=False,weights_retained=False,checkpoint_retained=False,resume_allowed=False,parameters=model.parameter_count())
    run=_private_run(run,create=True)
    with run_lock(run):
        _atomic_json(run/"run.json",receipt)
        interrupted=False
        def stop(*_):
            nonlocal interrupted
            interrupted=True
        prev={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            result=train_core(model=model,train=td,val=None,config=c,run=run,identity=digest(receipt),device=device,stop_after_steps=200,resource_only=True,stop_requested=lambda:interrupted or time.monotonic()-started>=110,**kwargs)
        finally:
            for sig,handler in prev.items():signal.signal(sig,handler)
        result.update(schema=SCHEMA,arm=a.arm,source_commit=source,identity=digest(receipt),checksums_sha256=CHECKSUMS,stats_sha256=STATS,actual_device="cuda:0",gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),end_to_end_seconds=time.monotonic()-started,guard_terminal_verified=False)
        _atomic_json(run/"status.json",result);print(json.dumps(result,allow_nan=False))
    return 0
if __name__=="__main__":sys.exit(main())
