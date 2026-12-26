#!/usr/bin/env python3
"""Arm C: original V1 architecture, new eligible corpus, explicit CUDA only."""
from pathlib import Path
import argparse
import json
import os
import re
import signal
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import digest,clean_source_commit
from train_compound import validated_config
MODEL={"vocab_size":940,"context_length":256,"d_model":192,"n_layers":4,"n_heads":6,"dropout":.1}
def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True);p.add_argument("--data",type=Path);p.add_argument("--checksums-sha256")
    p.add_argument("--run",type=Path);p.add_argument("--resume",action="store_true");p.add_argument("--stop-after-steps",type=int)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    a=p.parse_args(argv);c=json.loads(a.config.read_text())
    if c.get("schema")!="rtttl-v1-release-job-v1" or c.get("model")!=MODEL or c.get("training",{}).get("control_dropout")!=0:
        p.error("Arm C requires exact original V1 architecture; no learned control dropout")
    # Same bounded training/config validation as the compound family.
    validated_config({**c,"schema":"rtttl-compound-job-v1","model":{"context_events":256,"d_model":192,"n_layers":4,"n_heads":6,"dropout":.1}})
    if a.plan:
        print(json.dumps(dict(arm="C",status="plan-only",device="cuda",config_sha256=digest(c),architecture=c["model"],fresh_weights=True,training_started=False),indent=2));return 0
    if not all((a.data,a.checksums_sha256,a.run)) or a.stop_after_steps is not None and a.stop_after_steps<1:p.error("Exact private corpus/run and optional positive step bound required")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_atomic_json,_read_json,_owned_file,train_core
    from rtttl_gen.v1_release_training import V1ReleaseDataset,collate_v1_release,v1_release_loss,v1_release_validate,v1_group_counts
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.tokenizer import EventTokenizer
    if not torch.cuda.is_available():p.error("CUDA unavailable; no model or dataset opened")
    if not re.match(r"^2\.(?:[6-9]|[1-9]\d+)\.",torch.__version__):p.error("Reviewed newer torch weights-only path required")
    source=clean_source_commit(ROOT);run=a.run.absolute()
    if run.resolve().is_relative_to(ROOT):p.error("Use private run outside source")
    train,val,proof=verified_corpus(a.data,a.checksums_sha256,c["minimum_real_families"])
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.manual_seed(c["seed"]);torch.cuda.manual_seed_all(c["seed"]);device=torch.device("cuda")
    td=V1ReleaseDataset(train,256,c["training"]["augment_semitones"],c["seed"]);vd=V1ReleaseDataset(val,256)
    model=TransformerLM(**MODEL).to(device)
    receipt=dict(schema="rtttl-v1-release-run-v1",arm="C",source_commit=source,config=c,corpus=proof,tokenizer=EventTokenizer().to_dict(),
        runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,device_name=torch.cuda.get_device_name(0),compute=list(torch.cuda.get_device_capability(0))),parameters=model.parameter_count())
    identity=digest(receipt);run=_private_run(run,create=not a.resume)
    with run_lock(run):
        f=run/"run.json"
        if a.resume:
            _owned_file(f)
            if _read_json(f)!=receipt:raise ValueError("Run identity drift")
        else:_atomic_json(f,receipt)
        interrupted=False
        def stop(signum,frame):
            nonlocal interrupted
            interrupted=True
        prev={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
        try:
            result=train_core(model=model,train=td,val=vd,config=c,run=run,identity=identity,device=device,
                stop_after_steps=a.stop_after_steps,resume=a.resume,stop_requested=lambda:interrupted,
                loss_fn=v1_release_loss,collate_fn=collate_v1_release,validation_fn=v1_release_validate,group_counts_fn=v1_group_counts)
        finally:
            for sig,handler in prev.items():signal.signal(sig,handler)
        result.update(identity=identity,arm="C",actual_device="cuda",peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        _atomic_json(run/"status.json",result);print(json.dumps(result,indent=2))
    return 0
if __name__=="__main__":sys.exit(main())
