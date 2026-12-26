"""Guard-supervised H editor training and deterministic corruption validation.

Private numeric scalar receipts only. This is pitch repair, not an acoustic
transcription or model-generation benchmark. CPU core exists for unit tests;
production entrypoint requires separately reviewed native CUDA.
"""
from __future__ import annotations
from pathlib import Path
import math
import json
from uuid import uuid4
import random
import time
import os
import torch
from .compound_editor import (EditorDataset,make_example,editor_tensors,collate_editor,editor_loss,restore_selected,MASK)
from .compound_training import save_state,load_state,_atomic_json,_owned_file
from .evaluation_protocol import digest,sha_file
from .rtttl import song_from_dict

CORRUPTIONS=("clean","masked","semitone","octave","mixed")
VALIDATION_PROTOCOL={"schema":"rtttl-editor-corruption-validation-v1","corruptions":list(CORRUPTIONS),
    "seed":77027,"selection":"one fixed seeded pitched-span per song and corruption; same span across strata",
    "denominator":"selected pitched events; observed clean/corrupt/masked separately; one span per song per stratum",
    "baseline":"unchanged observed pitch; masked has no observed pitch",
    "locks":"outside selection pitch, rests, exact rhythm, BPM",
    "acoustic_accuracy":False}
VALIDATION_SHA=digest(VALIDATION_PROTOCOL)
INTEGER_METRICS=("targets","top1","top3","spans","exact_spans","clean_notes","false_clean_edits","corrupted_notes","corrected_corruptions","masked_notes")

def fixed_example(song,index,corruption,context):
    if corruption not in CORRUPTIONS:raise ValueError("Unknown validation stratum")
    seed=VALIDATION_PROTOCOL["seed"]+9176*index
    rng=random.Random(seed)
    pitched=[j for j,e in enumerate(song.events) if e.pitch is not None]
    if not pitched:raise ValueError("No editable pitched event")
    anchor=rng.choice(pitched);size=rng.randint(1,min(16,len(song.events)))
    start=max(0,min(anchor-rng.randint(0,size-1),len(song.events)-size))
    return make_example(song,start,start+size,context_events=context,seed=seed,corruption=corruption)

def _ratio(n,d):return n/d if d else None

def pitched_real_training_families(data,proof,songs):
    """Count distinct real families with actual editable notes in verified train."""
    path=Path(data)/"train.jsonl";expected=proof["verified"]["train.jsonl"]
    if path.is_symlink() or sha_file(path)!=expected:raise ValueError("Editor train roster drift")
    families=set();count=0
    with path.open(encoding="utf8") as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line)
            if count>=len(songs) or song_from_dict(r["song"])!=songs[count] or type(r["provenance"]["synthetic"]) is not bool:raise ValueError("Exact editor train row drift")
            if not r["provenance"]["synthetic"] and any(e.pitch is not None for e in songs[count].events):
                families.add(r["family_id"])
            count+=1
    if count!=len(songs) or sha_file(path)!=expected:raise ValueError("Editor train roster changed")
    return len(families)

@torch.no_grad()
def validate_editor(model,songs,device,batch_size=4):
    """Fixed validation set, actual integer denominators, scalar outputs only."""
    if not songs or type(batch_size) is not int or not 1<=batch_size<=32:raise ValueError("Nonempty validation songs and bounded batch required")
    roster=[(i,s) for i,s in enumerate(songs) if any(e.pitch is not None for e in s.events)]
    if not roster:raise ValueError("No pitched validation music")
    previous=model.training;model.eval();strata={}
    try:
        for corruption in CORRUPTIONS:
            total={k:0 for k in INTEGER_METRICS};total.update(nll=0.,lock_checked_spans=0,lock_passed_spans=0,unchanged_correct=0,unchanged_observed_targets=0)
            for offset in range(0,len(roster),batch_size):
                examples=[fixed_example(s,i,corruption,model.context_events) for i,s in roster[offset:offset+batch_size]]
                b={k:v.to(device) for k,v in collate_editor([editor_tensors(e,training=True) for e in examples]).items()}
                r=editor_loss(model,b)
                if not bool(torch.isfinite(r["nll"])):raise ValueError("Nonfinite editor validation")
                total["nll"]+=float(r["nll"])
                for k in INTEGER_METRICS:total[k]+=r[k]
                actual=b["target_pitch"]!=-100
                observed=actual&(b["pitch"]!=MASK)
                total["unchanged_correct"]+=int((observed&(b["pitch"]==b["target_pitch"])).sum())
                total["unchanged_observed_targets"]+=int(observed.sum())
                logits=model(**{k:b[k] for k in ("pitch","rhythm","selection","tempo","valid")})
                if not bool(torch.isfinite(logits).all()):raise ValueError("Nonfinite lock evaluator")
                predictions=logits.argmax(-1).cpu()
                for j,e in enumerate(examples):
                    repl={i:int(predictions[j,i-e.context_start])+60 for i in range(e.start,e.end) if e.source.events[i].pitch is not None}
                    repaired=restore_selected(e.source,e.start,e.end,repl)
                    locked=(repaired.bpm==e.source.bpm and len(repaired.events)==len(e.source.events)
                            and all((q.duration,q.dotted,q.pitch is None)==(a.duration,a.dotted,a.pitch is None) and
                              (e.start<=i<e.end or q.pitch==a.pitch) for i,(a,q) in enumerate(zip(e.source.events,repaired.events))))
                    total["lock_checked_spans"]+=1;total["lock_passed_spans"]+=int(locked)
                    if not locked:raise ValueError("Exact edit lock violated")
            if total["spans"]!=len(roster) or total["targets"]<=0 or total["clean_notes"]+total["corrupted_notes"]+total["masked_notes"]!=total["targets"]:
                raise ValueError("Editor validation denominator mismatch")
            masked_correct=total["top1"]-(total["clean_notes"]-total["false_clean_edits"])-total["corrected_corruptions"]
            if not 0<=masked_correct<=total["masked_notes"]:raise ValueError("Masked target numerator drift")
            total.update(masked_correct=masked_correct,masked_accuracy=_ratio(masked_correct,total["masked_notes"]),top1_rate=_ratio(total["top1"],total["targets"]),top3_rate=_ratio(total["top3"],total["targets"]),
                exact_span_rate=_ratio(total["exact_spans"],total["spans"]),false_clean_edit_rate=_ratio(total["false_clean_edits"],total["clean_notes"]),
                corruption_correction_rate=_ratio(total["corrected_corruptions"],total["corrupted_notes"]),
                unchanged_accuracy_observed_only=_ratio(total["unchanged_correct"],total["unchanged_observed_targets"]))
            strata[corruption]=total
        n=sum(r["targets"] for r in strata.values());nll=sum(r["nll"] for r in strata.values())
        return dict(protocol_sha256=VALIDATION_SHA,corruption_strata=strata,pitched_songs=len(roster),excluded_all_rest_songs=len(songs)-len(roster),
            selected_pitch_targets=n,nll_nats=nll,nll_per_selected_pitch=nll/n,acoustic_accuracy=None,generated_output=False,final_test_opened=False)
    finally:model.train(previous)

def _order(ds,epoch,seed,micro):
    indices=list(range(len(ds)));random.Random(seed+104729*epoch).shuffle(indices)
    return [indices[i:i+micro] for i in range(0,len(indices),micro)]

def editor_train_core(*,model,train,val,config,run,identity,device,stop_after_steps=None,resume=False,stop_requested=lambda:False):
    """Deterministic private resume; original numeric CPU fixture tests only."""
    t=config["training"];seed=config["seed"];micro=t["microbatch"];acc=t["accumulation"]
    opt=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"])
    planned=math.ceil(math.ceil(len(train)/micro)/acc)*t["epochs"]
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda" and t["precision"]=="fp16")
    torch.manual_seed(seed);random.seed(seed)
    if device.type=="cuda":torch.cuda.manual_seed_all(seed)
    step=epoch=cursor=targets_seen=stale=0;best=None;invocation_steps=0;started=time.monotonic()
    if resume:
        state=load_state(run,identity)
        if state.get("editor_schema")!="rtttl-editor-resume-v1" or state.get("planned")!=planned:raise ValueError("Editor state identity mismatch")
        for k in ("step","epoch","cursor","targets_seen","stale"):
            if type(state.get(k)) is not int or state[k]<0:raise ValueError("Invalid editor state cursor")
        step,epoch,cursor,targets_seen,stale,best=(state[k] for k in ("step","epoch","cursor","targets_seen","stale","best"))
        if step>planned or epoch>t["epochs"] or cursor>=len(_order(train,epoch,seed,micro)) or best is not None and (type(best) not in (int,float) or not math.isfinite(best) or best<0):raise ValueError("Editor state bounds drift")
        if state["order_sha256"]!=digest(_order(train,epoch,seed,micro)):raise ValueError("Editor order drift")
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"]);random.setstate(state["python_rng"])
        if device.type=="cuda":torch.cuda.set_rng_state_all(state["cuda_rng"])
    initial_step=step; invocation_id=uuid4().hex; observed_targets=0
    def checkpoint(is_best=False):
        save_state(run,dict(editor_schema="rtttl-editor-resume-v1",identity=identity,step=step,epoch=epoch,cursor=cursor,targets_seen=targets_seen,stale=stale,best=best,planned=planned,
            order_sha256=digest(_order(train,epoch,seed,micro)),model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
            cpu_rng=torch.get_rng_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=="cuda" else []),identity,best=is_best)
    def result(status):
        return dict(status=status,step=step,planned=planned,selected_pitch_targets_seen=targets_seen,parameters=model.parameter_count(),seconds=time.monotonic()-started,best_validation_nll_per_selected_pitch=best,observed_work_targets_this_invocation=observed_targets)
    while epoch<t["epochs"] and stale<t["patience"]:
        train.set_epoch(epoch);order=_order(train,epoch,seed,micro)
        if cursor>=len(order):raise ValueError("Invalid editor batch cursor")
        while cursor<len(order):
            if stop_requested():return result("cooperative-stop")
            groups=order[cursor:cursor+acc]
            batches=[collate_editor([train[i] for i in group]) for group in groups]
            count=sum(int((b["target_pitch"]!=-100).sum()) for b in batches)
            if count<=0:raise ValueError("Empty selected group")
            model.train();opt.zero_grad(set_to_none=True);nll=0.;actual=0
            update_started=time.monotonic()
            for b in batches:
                b={k:v.to(device) for k,v in b.items()}
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=scaler.is_enabled()):
                    r=editor_loss(model,b)
                loss=r["nll"]/count
                if not bool(torch.isfinite(loss)):raise ValueError("Nonfinite editor update")
                scaler.scale(loss).backward();nll+=float(r["nll"].detach());actual+=r["targets"]
            if actual!=count:raise ValueError("Selected pitch target drift")
            scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t["gradient_clip"],error_if_nonfinite=True)
            before=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()<before:raise RuntimeError("Skipped editor optimizer update")
            step+=1;invocation_steps+=1;targets_seen+=count;observed_targets+=count;cursor+=len(groups)
            if device.type=="cuda":torch.cuda.synchronize(device)
            event=dict(invocation_id=invocation_id,initial_committed_step=initial_step,step=step,epoch=epoch,targets=count,targets_seen=targets_seen,nll_nats=nll,gradient_norm=float(norm),seconds=time.monotonic()-update_started)
            log=run/"editor-updates.jsonl"
            if log.exists():_owned_file(log)
            fd=os.open(log,os.O_WRONLY|os.O_APPEND|os.O_CREAT|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,"a") as f:f.write(json.dumps(event,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
            if cursor==len(order):
                metrics=validate_editor(model,val,device,micro);score=metrics["nll_per_selected_pitch"]
                is_best=best is None or score<best
                if is_best:best=score;stale=0
                else:stale+=1
                epoch+=1;cursor=0;checkpoint(is_best)
                _atomic_json(run/"editor-validation-latest.json",dict(epoch=epoch,step=step,metrics=metrics,best=is_best))
                break
            if step%t["checkpoint_every"]==0 or stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:checkpoint()
            if stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:
                return result("cooperative-stop" if stop_requested() else "pilot-stopped")
        if stop_requested() or stop_after_steps is not None and invocation_steps>=stop_after_steps:break
    return result("complete" if epoch==t["epochs"] or stale>=t["patience"] else "cooperative-stop" if stop_requested() else "pilot-stopped")
