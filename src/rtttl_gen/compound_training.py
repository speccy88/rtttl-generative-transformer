"""CUDA-only production entry point; deterministic numeric unit core is separate.

No downloader, arbitrary checkpoint import, model generation, or test split access.
The owning external watchdog must supervise real CUDA work and handle host/GPU
pressure. This module handles finite optimizer boundaries and durable resume.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import time
from uuid import uuid4
import torch
from .compound_dataset import CompoundDataset,collate_compound
from .compound_model import CompoundTransformer,compound_loss
from .compound_tokenizer import CompoundTokenizer
from .evaluation_protocol import digest,sha_file,clean_source_commit,SHA
from .rtttl import song_from_dict

SCHEMA="rtttl-compound-training-v1"

def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))
def _read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]
def verified_corpus(data,expected_checksums_sha256,min_real_families):
    """Accept exact reviewed V2 corpus, never open final test songs."""
    return _verified_corpus(data,expected_checksums_sha256,min_real_families,resource_only=False)

def verified_resource_pilot_corpus(data,expected_checksums_sha256):
    """Nonqualifying real-only pilot; standard release eligibility unchanged."""
    return _verified_corpus(data,expected_checksums_sha256,60,resource_only=True)

def _verified_corpus(data,expected_checksums_sha256,min_real_families,*,resource_only):
    data=Path(data)
    if type(min_real_families) is not int or min_real_families<3:raise ValueError("Explicit minimum real family threshold required")
    if not isinstance(expected_checksums_sha256,str) or not SHA.fullmatch(expected_checksums_sha256):
        raise ValueError("Exact independently supplied checksums pin required")
    if sha_file(data/"checksums.json")!=expected_checksums_sha256:raise ValueError("Corpus checksum receipt drift")
    checksums=_read_json(data/"checksums.json")
    expected={"train.jsonl","val.jsonl","test.jsonl","tokenizer.json","manifest.jsonl","audit.jsonl","stats.json"}
    if not isinstance(checksums,dict) or set(checksums)!=expected or not all(isinstance(v,str) and SHA.fullmatch(v) for v in checksums.values()):
        raise ValueError("Malformed corpus checksum receipt")
    for name in expected-{"test.jsonl"}:
        if sha_file(data/name)!=checksums[name]:raise ValueError("Corpus member drift: "+name)
    stats=_read_json(data/"stats.json")
    if (stats.get("schema")!="rtttl-v2-release-dataset-v1" or stats.get("fixture_only") is not resource_only
        or stats.get("release_dataset_eligible") is not (not resource_only) or stats.get("leakage_checks_passed") is not True
        or type(stats.get("independent_real_families")) is not int or stats["independent_real_families"]<min_real_families):
        raise ValueError("Release corpus eligibility, real family threshold or leakage proof unavailable")
    manifest=_read_jsonl(data/"manifest.jsonl")
    if resource_only and any(r.get("status")=="synthetic_retained" for r in manifest):raise ValueError("Resource pilot accepts actual real families only")
    from .family_gate import real_training_family_count
    real_train_families=real_training_family_count(manifest,stats)
    if real_train_families<min_real_families:raise ValueError("Insufficient independent real TRAINING families")
    kept={};families={}
    for r in manifest:
        if r.get("status") not in ("retained","synthetic_retained"):continue
        ident,family,split=r.get("id"),r.get("family_id"),r.get("split")
        if not isinstance(ident,str) or not ident or ident in kept or not isinstance(family,str) or not family or split not in ("train","validation","test") or family in families and families[family]!=split:
            raise ValueError("Ambiguous retained IDs or cross-split family")
        if r["status"]=="synthetic_retained" and split!="train":raise ValueError("Synthetic heldout leakage")
        kept[ident]=r;families[family]=split
    actual_real_families={r["family_id"] for r in kept.values() if r["status"]=="retained"}
    if len(actual_real_families)!=stats["independent_real_families"] or not isinstance(stats.get("review_sha256"),str) or not SHA.fullmatch(stats["review_sha256"]):raise ValueError("Real family summary or review identity drift")
    results={}
    for name,split in (("train","train"),("val","validation")):
        rows=_read_jsonl(data/(name+".jsonl"));seen=set();songs=[]
        for r in rows:
            ident=r.get("id");m=kept.get(ident)
            if not m or ident in seen or m["split"]!=split or r.get("family_id")!=m["family_id"] or r.get("source")!=m.get("source_id") or not isinstance(r.get("source_sha256"),str) or not SHA.fullmatch(r["source_sha256"]):
                raise ValueError("Split row identity mismatch")
            pr=r.get("provenance")
            if not isinstance(pr,dict) or pr.get("normalized_id")!=m.get("normalized_id") or type(pr.get("synthetic")) is not bool or pr["synthetic"]!=(m["status"]=="synthetic_retained"):
                raise ValueError("Provenance mismatch")
            song=song_from_dict(r["song"])
            songs.append(song);seen.add(ident)
        if not rows or seen!={i for i,m in kept.items() if m["split"]==split}:
            raise ValueError("Split roster mismatch")
        counts=stats.get("split_counts",{}).get(name,{})
        if counts.get("records")!=len(rows) or counts.get("events")!=sum(len(s.events) for s in songs) or counts.get("families")!=len({r["family_id"] for r in rows}):
            raise ValueError("Corpus summary mismatch")
        results[name]=songs
    return results["train"],results["val"],dict(checksums_sha256=expected_checksums_sha256,verified={k:v for k,v in checksums.items() if k!="test.jsonl"},
        unopened_test_sha256=checksums["test.jsonl"],review_sha256=stats["review_sha256"],independent_real_families=stats["independent_real_families"],independent_real_training_families=real_train_families,**({"resource_only":True,"release_dataset_eligible":False} if resource_only else {}))

def bucket_order(dataset,epoch,seed,batch_size):
    """Length bucket, shuffle within bounded pools, then shuffle full batches."""
    if batch_size<1:raise ValueError("Positive microbatch required")
    rng=random.Random(seed+epoch*104729)
    ordered=sorted(range(len(dataset)),key=lambda i:min(dataset.context_events-1,len(dataset.songs[dataset.windows[i][0]].events)-dataset.windows[i][1]))
    buckets=[]
    for start in range(0,len(ordered),batch_size*16):
        pool=ordered[start:start+batch_size*16];rng.shuffle(pool)
        buckets.extend(pool[i:i+batch_size] for i in range(0,len(pool),batch_size))
    rng.shuffle(buckets)
    if sorted(i for batch in buckets for i in batch)!=list(range(len(dataset))):raise ValueError("Training order is not a permutation")
    return buckets

def _atomic_json(path,value):
    temp=path.with_name(path.name+".tmp")
    fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w") as f:
        json.dump(value,f,sort_keys=True,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(temp,path);_fsync_dir(path.parent)
def _fsync_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def _owned_file(path):
    s=path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=os.getuid() or s.st_mode&0o077:
        raise ValueError("Owned private regular checkpoint required")
    return s
def _private_run(path,create=False):
    path=Path(path).absolute()
    if create:path.mkdir(parents=False,mode=0o700,exist_ok=False)
    if path.resolve()!=path:raise ValueError("Run path must not traverse symlinks")
    s=path.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:raise ValueError("Owned private run directory required")
    return path

@contextmanager
def run_lock(run):
    lock=run/"trainer.lock"
    fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    try:
        with os.fdopen(fd,"w") as f:f.write(str(os.getpid())+"\n");f.flush();os.fsync(f.fileno())
        yield
    finally:
        # Remove only our exact file, not another owner's replacement.
        _owned_file(lock)
        if lock.read_text().strip()!=str(os.getpid()):raise RuntimeError("Run lock ownership lost")
        lock.unlink();_fsync_dir(run)

def save_state(run,state,identity,best=False,*,direct=False):
    """Content-addressed owned state, atomic pointer, no arbitrary state input."""
    step=state["step"]
    temp=run/("state-%09d.tmp"%step)
    if direct:
        from .checkpoint_direct import save_direct_state,sha256_owned
        sha=save_direct_state(temp,state,torch.save)
        state_hash=sha256_owned
    else:
        fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as f:
            torch.save(state,f);f.flush();os.fsync(f.fileno())
        sha=sha_file(temp);state_hash=sha_file
    name="state-%09d-%s.pt"%(step,sha)
    dest=run/name
    if dest.exists():raise ValueError("Duplicate state write refused")
    os.rename(temp,dest);_fsync_dir(run)
    pointer=dict(schema=SCHEMA,identity=identity,step=step,sha256=sha,file=name)
    index_path=run/"state-index.json"
    old_index=None
    if index_path.exists():
        _owned_file(index_path);old_index=_read_json(index_path)
        if not isinstance(old_index,dict) or set(old_index)!={"latest","best"}:
            raise ValueError("Saved checkpoint index malformed")
        for previous in old_index.values():
            if previous is not None:_validate_pointer(previous,identity)
    old_best=old_index["best"] if old_index else None
    if old_index and old_index["latest"]["step"]>=step:
        raise ValueError("Nonmonotonic state write refused")
    new_index=dict(latest=pointer,best=pointer if best else old_best)
    _atomic_json(index_path,new_index)
    if _read_json(index_path)!=new_index:raise ValueError("Checkpoint index readback mismatch")
    # Latest and best pointers commit together in a single atomic index.
    active={p["file"] for p in new_index.values() if p is not None}
    for previous in (old_index or {}).values():
        if previous is None or previous["file"] in active:continue
        old=run/previous["file"]
        if not old.exists():continue
        _owned_file(old)
        if state_hash(old)!=previous["sha256"]:raise ValueError("Superseded state drift; retained")
        old.unlink();_fsync_dir(run)
    return pointer

def _validate_pointer(p,identity):
    if not isinstance(p,dict) or set(p)!={"schema","identity","step","sha256","file"} or p["schema"]!=SCHEMA or p["identity"]!=identity or type(p["step"]) is not int or p["step"]<0 or not isinstance(p["sha256"],str) or not SHA.fullmatch(p["sha256"]) or p["file"]!="state-%09d-%s.pt"%(p["step"],p["sha256"]):
        raise ValueError("Checkpoint pointer invalid or identity drift")

def load_state(run,identity,*,direct=False):
    pointer_file=run/"state-index.json";_owned_file(pointer_file)
    index=_read_json(pointer_file)
    if not isinstance(index,dict) or set(index)!={"latest","best"}:raise ValueError("Checkpoint index malformed")
    p=index["latest"];_validate_pointer(p,identity)
    if index["best"] is not None:_validate_pointer(index["best"],identity)
    path=run/p["file"];_owned_file(path)
    # Never use ordinary unrestricted pickle loader, even on trusted state.
    # Root-reviewed runtime must be >=2.6; actual training stack pin external.
    m=re.match(r"^(\d+)\.(\d+)",torch.__version__)
    if not m or tuple(map(int,m.groups()))<(2,6):raise ValueError("Reviewed weights-only loader requires newer PyTorch")
    if direct:
        from .checkpoint_direct import DirectReader,hash_reader,owned_stat
        held=_owned_file(path)
        with DirectReader(path) as f:
            if owned_stat(held)!=owned_stat(f.identity) or hash_reader(f)!=p["sha256"]:raise ValueError("Saved checkpoint digest mismatch")
            state=torch.load(f,map_location="cpu",weights_only=True)
            f.verify_unchanged()
    else:
        held=_owned_file(path)
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd,"rb") as f:
            current=os.fstat(f.fileno())
            if (held.st_dev,held.st_ino,held.st_size)!=(current.st_dev,current.st_ino,current.st_size):raise ValueError("Checkpoint replaced during open")
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
            if h.hexdigest()!=p["sha256"]:raise ValueError("Saved checkpoint digest mismatch")
            f.seek(0);state=torch.load(f,map_location="cpu",weights_only=True)
    if state.get("identity")!=identity or state.get("step")!=p["step"]:raise ValueError("Checkpoint identity/step mismatch")
    return state

@torch.no_grad()
def validate(model,dataset,batch_size,device):
    model.eval();tot=dict(nll=0.,stop_nll=0.,pitch_nll=0.,duration_nll=0.,final_stop_nll=0.,events=0,endings=0)
    for start in range(0,len(dataset),batch_size):
        b={k:v.to(device) for k,v in collate_compound([dataset[i] for i in range(start,min(start+batch_size,len(dataset)))]).items()}
        r=compound_loss(model,b)
        for k in tot:tot[k]+=r[k].item() if isinstance(r[k],torch.Tensor) else r[k]
    if not tot["events"] or not math.isfinite(tot["nll"]):raise ValueError("Validation unavailable or nonfinite")
    tot["bits_per_event"]=tot["nll"]/math.log(2)/tot["events"]
    return tot

def train_core(*,model,train,val,config,run,identity,device,stop_after_steps=None,resume=False,stop_requested=lambda:False,loss_fn=compound_loss,collate_fn=collate_compound,validation_fn=validate,group_counts_fn=None,resource_only=False,direct_checkpoint_io=False,record_standard_progress=False):
    """Caller owns device admission and external guard. CPU used only in tests."""
    t=config["training"];seed=config["seed"];micro=t["microbatch"];acc=t["accumulation"]
    batches=math.ceil(len(train)/micro);updates_per_epoch=math.ceil(batches/acc)
    # bucket pools each contain a multiple of microbatch except final pool.
    standard_planned=updates_per_epoch*t["epochs"]
    if record_standard_progress and resource_only:raise ValueError("Standard progress cannot be recorded for resource-only mode")
    if resource_only and (resume or stop_after_steps!=200 or val is not None):raise ValueError("Resource-only mode is fresh exactly 200 update limit, no validation or checkpoint reuse")
    planned=max(200,standard_planned) if resource_only else standard_planned
    epochs=max(t["epochs"],math.ceil(planned/updates_per_epoch)) if resource_only else t["epochs"]
    warmup=max(0,min(planned-1,int(planned*t["warmup_fraction"])))
    def lr_factor(step):
        if warmup and step<warmup:return (step+1)/warmup
        progress=min(1.,max(0.,(step-warmup)/max(1,planned-warmup-1)))
        return t["min_lr_ratio"]+(1-t["min_lr_ratio"])*.5*(1+math.cos(math.pi*progress))
    optimizer=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    amp=device.type=="cuda" and t["precision"]=="fp16"
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    step=epoch=cursor=events_seen=stale=0;best_loss=None;patience_anchor=None
    random.seed(seed);torch.manual_seed(seed)
    if device.type=="cuda":torch.cuda.manual_seed_all(seed)
    if resume:
        state=load_state(run,identity,direct=direct_checkpoint_io)
        if state["planned"]!=planned:raise ValueError("Schedule identity drift")
        model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]);scaler.load_state_dict(state["scaler"])
        step,epoch,cursor,events_seen,stale,best_loss,patience_anchor=(state[k] for k in ("step","epoch","cursor","events_seen","stale","best_loss","patience_anchor"))
        random.setstate(state["python_rng"]);torch.set_rng_state(state["cpu_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state["order_sha256"]!=digest(bucket_order(train,epoch,seed,micro)) or not 0<=cursor<=batches:raise ValueError("Saved sampler order/cursor drift")
    invocation_steps=0;started=time.monotonic();invocation_id=uuid4().hex
    initial_step=step
    observed_work_events=0
    def checkpoint(best=False):
        state=dict(identity=identity,step=step,epoch=epoch,cursor=cursor,events_seen=events_seen,stale=stale,best_loss=best_loss,patience_anchor=patience_anchor,planned=planned,
            order_sha256=digest(bucket_order(train,epoch,seed,micro)),model=model.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),python_rng=random.getstate(),cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else [])
        return save_state(run,state,identity,best,direct=direct_checkpoint_io)
    if not resume and not resource_only:checkpoint()
    def standard_progress(result):
        # Only reviewed standard native caller opts in. Existing historical
        # training/status schemas and resource-only output remain unchanged.
        if record_standard_progress:
            status=result["status"]
            reason=("full-schedule" if epoch==t["epochs"] else "patience") if status=="complete" else "cooperative" if status=="cooperative-stop" else "segment-update-limit"
            result.update(completed_epochs=epoch,stale_validations=stale,stop_reason=reason)
        return result
    def resource_result():
        return dict(status="resource-pilot-complete" if step==200 else "resource-pilot-partial",step=step,planned=planned,standard_planned=standard_planned,events_seen=events_seen,parameters=model.parameter_count(),seconds=time.monotonic()-started,observed_work_events_this_invocation=observed_work_events,resource_only=True,quality_evaluated=False,release_eligible=False,weights_retained=False,checkpoint_retained=False)
    while epoch<epochs and stale<t["patience"]:
        order=bucket_order(train,epoch,seed,micro)
        if len(order)!=batches:raise ValueError("Unexpected bucket batch count")
        train.set_epoch(epoch)
        while cursor<len(order):
            if stop_requested():
                if resource_only:return resource_result()
                current=_read_json(run/"state-index.json")["latest"]["step"]
                if current<step:checkpoint()
                return standard_progress(dict(status="cooperative-stop",step=step,planned=planned,events_seen=events_seen,parameters=model.parameter_count(),seconds=time.monotonic()-started,observed_work_events_this_invocation=observed_work_events))
            update_started=time.monotonic()
            groups=order[cursor:cursor+acc]
            # Count denominators before forward; no equal microbatch weighting.
            group_events=sum(min(train.context_events-1,len(train.songs[train.windows[i][0]].events)-train.windows[i][1]) for group in groups for i in group)
            group_units=group_events
            if group_counts_fn is not None:
                expected_events,group_units=group_counts_fn(train,groups)
                if expected_events!=group_events:raise ValueError("Original event count mismatch")
            if group_events<=0 or group_units<=0:raise ValueError("No active original events")
            optimizer.zero_grad(set_to_none=True);model.train();nll=0.;actual=0;actual_units=0
            for group in groups:
                b={k:v.to(device) for k,v in collate_fn([train[i] for i in group]).items()}
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                    r=loss_fn(model,b);loss=r["nll"]/group_units
                if not bool(torch.isfinite(loss)):raise RuntimeError("Nonfinite compound loss")
                scaler.scale(loss).backward();actual+=r["events"];actual_units+=r["loss_denominator"];nll+=r["nll"].detach().item()
            if actual!=group_events or actual_units!=group_units:raise ValueError("Event/loss denominator drift")
            scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t["gradient_clip"],error_if_nonfinite=True)
            before=scaler.get_scale();scaler.step(optimizer);scaler.update()
            if scaler.get_scale()<before:raise RuntimeError("Skipped optimizer update; retained previous checkpoint")
            scheduler.step();cursor+=len(groups);step+=1;invocation_steps+=1;events_seen+=actual
            if device.type=="cuda":torch.cuda.synchronize(device)
            update_seconds=time.monotonic()-update_started
            observed_work_events+=actual
            event=dict(invocation_id=invocation_id,initial_committed_step=initial_step,step=step,epoch=epoch,events=actual,committed_history_candidate_events=events_seen,nll=nll,loss_denominator=actual_units,gradient_norm=float(norm),lr=optimizer.param_groups[0]["lr"],seconds=update_seconds,events_per_second=actual/update_seconds if update_seconds>0 else None)
            log=run/"updates.jsonl"
            if log.exists():_owned_file(log)
            fd=os.open(log,os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"a") as f:f.write(json.dumps(event,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
            if resource_only:
                if stop_requested() or step>=200:return resource_result()
                if cursor==len(order):
                    epoch+=1;cursor=0;break
                continue
            if cursor==len(order):
                metrics=validation_fn(model,val,micro,device)
                value=metrics["bits_per_event"]
                is_best=best_loss is None or value<best_loss
                if is_best:best_loss=value
                if patience_anchor is None or value<patience_anchor-t["min_delta"]:
                    patience_anchor=value;stale=0
                else:stale+=1
                epoch+=1;cursor=0
                checkpoint(is_best)
                _atomic_json(run/"validation-latest.json",dict(epoch=epoch,step=step,metrics=metrics,best=is_best))
                break
            if step%t["checkpoint_every"]==0 or stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:
                checkpoint()
            if stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:
                return standard_progress(dict(status="cooperative-stop" if stop_requested() else "pilot-stopped",step=step,planned=planned,events_seen=events_seen,parameters=model.parameter_count(),seconds=time.monotonic()-started,observed_work_events_this_invocation=observed_work_events))
        if stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:break
    if resource_only:return resource_result()
    return standard_progress(dict(status="complete" if epoch==t["epochs"] or stale>=t["patience"] else "cooperative-stop" if stop_requested() else "pilot-stopped",step=step,planned=planned,events_seen=events_seen,parameters=model.parameter_count(),seconds=time.monotonic()-started,observed_work_events_this_invocation=observed_work_events,best_validation_bits_per_event=best_loss))
