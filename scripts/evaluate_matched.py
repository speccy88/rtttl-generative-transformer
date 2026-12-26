#!/usr/bin/env python3
"""Private C/D/E/F validation-only matched-likelihood evaluator; external guard required."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import digest,sha_file,clean_source_commit,SHA
from prepare_athena_jobs import JOBS, SM75_TORCH

def evaluate(a):
    import torch
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_owned_file,_read_json,_validate_pointer,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.compound_tokenizer import CompoundTokenizer
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.matched_likelihood import evaluate_matched
    if torch.__version__!=SM75_TORCH or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5):
        raise ValueError("Exact reviewed native CUDA stack required; no fallback")
    source=clean_source_commit(ROOT);run=_private_run(a.run)
    out=Path(a.output).absolute()
    if out.resolve()!=out or out.is_relative_to(ROOT) or out.is_relative_to(run) or out.exists():
        raise ValueError("New separate private output required")
    arm,_,config_file,parameters=next(row for row in JOBS if row[0]==a.arm)
    config=json.loads((ROOT/"configs"/config_file).read_text())
    with run_lock(run):
        receipt_path=run/"run.json";_owned_file(receipt_path)
        if sha_file(receipt_path)!=a.run_sha256:raise ValueError("Exact owned run receipt mismatch")
        r=_read_json(receipt_path);identity=digest(r)
        rep="v1" if arm=="C" else "compound"
        tok=EventTokenizer() if rep=="v1" else CompoundTokenizer()
        if r.get("schema")!=("rtttl-v1-release-run-v1" if arm=="C" else "rtttl-compound-run-v1") or r.get("config")!=config or r.get("parameters")!=parameters or r.get("tokenizer")!=tok.to_dict() or r.get("runtime",{}).get("torch")!=SM75_TORCH or r.get("runtime",{}).get("compute")!=[7,5]:
            raise ValueError("Run/config/device identity mismatch")
        index_path=run/"state-index.json";_owned_file(index_path)
        index=_read_json(index_path)
        if set(index)!={"latest","best"}:raise ValueError("Invalid state index")
        p=index["best"];_validate_pointer(p,identity);_validate_pointer(index["latest"],identity)
        if p["sha256"]!=a.artifact_sha256 or p["step"]<1 or index["latest"]["step"]<p["step"]:
            raise ValueError("Selected artifact mismatch")
        path=run/p["file"];held=_owned_file(path)
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:
            current=os.fstat(f.fileno())
            if (current.st_dev,current.st_ino,current.st_size)!=(held.st_dev,held.st_ino,held.st_size):raise ValueError("Owned state changed")
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
            if h.hexdigest()!=a.artifact_sha256:raise ValueError("Artifact hash mismatch")
            f.seek(0);state=torch.load(f,map_location="cpu",weights_only=True)
        if state.get("identity")!=identity or state.get("step")!=p["step"] or type(state.get("events_seen")) is not int or state["events_seen"]<1:
            raise ValueError("Selected checkpoint state mismatch")
        _,val,proof=verified_corpus(a.data,a.checksums_sha256,config["minimum_real_families"])
        if r.get("corpus")!=proof:raise ValueError("Exact training/validation scope mismatch")
        model=TransformerLM(**config["model"]) if rep=="v1" else CompoundTransformer(**config["model"])
        model.load_state_dict(state["model"],strict=True)
        if model.parameter_count()!=parameters:raise ValueError("Parameter count mismatch")
        seen=state["events_seen"];del state
        model.to("cuda")
        if not all(p.device.type=="cuda" for p in model.parameters()):raise ValueError("Model not CUDA resident")
        torch.cuda.synchronize()
        import time
        started=time.monotonic()
        results=evaluate_matched(model,val,representation=rep,device="cuda",batch_size=4)
        torch.cuda.synchronize();seconds=time.monotonic()-started
        report=dict(schema="rtttl-matched-validation-receipt-v1",phase="validation",arm=arm,source_commit=source,training_source_commit=r["source_commit"],
            run_sha256=a.run_sha256,artifact_sha256=a.artifact_sha256,config_sha256=digest(config),
            checksums_sha256=a.checksums_sha256,validation_sha256=proof["verified"]["val.jsonl"],train_sha256=proof["verified"]["train.jsonl"],
            parameters=parameters,selected_step=p["step"],selected_events_seen=seen,training_runtime=r["runtime"],
            evaluation_runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,device_name=torch.cuda.get_device_name(0),compute=[7,5],precision="fp32",actual_device="cuda"),
            evaluation_seconds=seconds,metrics=results,guard_terminal_verified=False,final_test_opened=False)
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        _atomic_json(out/"matched.json",report)
        print(json.dumps(dict(status="provisional-private-validation",receipt_sha256=sha_file(out/"matched.json"),guard_terminal_verified=False,release_authorized=False)))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--arm",choices="CDEF",required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    for k in ("run","data","output"):p.add_argument("--"+k,type=Path)
    for k in ("run-sha256","artifact-sha256","checksums-sha256"):p.add_argument("--"+k)
    a=p.parse_args()
    if a.plan:
        print(json.dumps(dict(status="plan-only",arm=a.arm,phase="validation",actual_execution=False,final_test_opened=False,external_guard_required=True)));return 0
    if not all((a.run,a.data,a.output)) or not all(isinstance(x,str) and SHA.fullmatch(x) for x in (a.run_sha256,a.artifact_sha256,a.checksums_sha256)):
        p.error("Exact reviewed owned input/output paths and digests required")
    try:evaluate(a)
    except (ValueError,OSError,RuntimeError) as e:
        print(json.dumps(dict(status="withheld",reason=str(e),release_authorized=False)));return 2
    return 0
if __name__=="__main__":sys.exit(main())
