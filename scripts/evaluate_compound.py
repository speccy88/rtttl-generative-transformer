#!/usr/bin/env python3
"""Guarded private fixed-suite compound evaluation, no note/audio output."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import SHA,clean_source_commit,digest,sha_file,verify_confirmation_seal,prompts,CONTROLS,protocol_sha
from prepare_athena_jobs import JOBS,SM75_TORCH,exact_json

def verified_final_test(data,proof):
    """Call only after exact confirmation seal and new durable intent."""
    from rtttl_gen.novelty_gate import _regular
    from rtttl_gen.rtttl import song_from_dict
    root=Path(data);expected=proof["unopened_test_sha256"]
    for name in ("manifest.jsonl","stats.json"):
        _regular(root/name)
        if sha_file(root/name)!=proof["verified"][name]:raise ValueError("Final test metadata drift")
    roster={}
    with (root/"manifest.jsonl").open() as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line)
            if r.get("status")=="retained" and r.get("split")=="test":
                if r["id"] in roster:raise ValueError("Duplicate test manifest")
                roster[r["id"]]=r
    stats=json.loads((root/"stats.json").read_text())["split_counts"]["test"]
    path=root/"test.jsonl";held=_regular(path)
    if held.st_size>256*1024*1024:raise ValueError("Final test byte bound")
    songs=[];seen=set();families=set()
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:
        s=os.fstat(f.fileno())
        if (s.st_dev,s.st_ino,s.st_size)!=(held.st_dev,held.st_ino,held.st_size):raise ValueError("Final test replaced")
        def check():
            f.seek(0);h=hashlib.sha256()
            for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
            if h.hexdigest()!=expected:raise ValueError("Final test hash drift")
            f.seek(0)
        check()
        while True:
            line=f.readline(4*1024*1024+1)
            if not line:break
            if len(line)>4*1024*1024:raise ValueError("Final row bound")
            r=json.loads(line);i=r.get("id");m=roster.get(i)
            if m is None or i in seen or r.get("family_id")!=m.get("family_id") or r.get("source")!=m.get("source_id") or not isinstance(r.get("source_sha256"),str) or not SHA.fullmatch(r["source_sha256"]) or r.get("provenance",{}).get("synthetic") is not False or r["provenance"].get("normalized_id")!=m.get("normalized_id"):
                raise ValueError("Final exact row identity mismatch")
            songs.append(song_from_dict(r["song"]));seen.add(i);families.add(r["family_id"])
        check()
    if seen!=set(roster) or not songs or stats.get("records")!=len(songs) or stats.get("families")!=len(families) or stats.get("events")!=sum(len(s.events) for s in songs):raise ValueError("Final test roster/counts mismatch")
    return songs

def execute(a):
    import torch
    from rtttl_gen.compound_training import verified_corpus,_private_run,run_lock,_owned_file,_read_json,_validate_pointer,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.compound_tokenizer import CompoundTokenizer
    from rtttl_gen.compound_sampling import sample_compound
    from rtttl_gen.compound_final import identity,evaluate_attempt,summarize_attempts
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.novelty_gate import common_reference,bind_owned_best_checkpoint,screen_local
    if torch.__version__!=SM75_TORCH or torch.version.cuda!="12.6" or not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5):raise ValueError("Exact native CUDA required; no CPU fallback")
    source=clean_source_commit(ROOT);run=_private_run(a.run)
    out=Path(a.output).absolute()
    if out.resolve()!=out or out.is_relative_to(ROOT) or out.is_relative_to(run) or out.exists():raise ValueError("New separate private evaluation output required")
    _,_,cfg,parameters=next(r for r in JOBS if r[0]==a.arm)
    c=json.loads((ROOT/"configs"/cfg).read_text())
    ids=identity(a.phase,a.sampler);roster=prompts(a.phase,"fixed")
    with run_lock(run):
        f=run/"run.json";_owned_file(f)
        if sha_file(f)!=a.run_sha256:raise ValueError("Exact reviewed training receipt required")
        receipt=_read_json(f);rid=digest(receipt)
        if receipt.get("schema")!="rtttl-compound-run-v1" or receipt.get("config")!=c or receipt.get("parameters")!=parameters or receipt.get("tokenizer")!=CompoundTokenizer().to_dict() or receipt.get("runtime",{}).get("torch")!=SM75_TORCH or receipt.get("runtime",{}).get("compute")!=[7,5]:raise ValueError("Exact compound run mismatch")
        # Train/val and metadata only. No test data read before seal.
        _,val,proof=verified_corpus(a.data,a.checksums_sha256,c["minimum_real_families"])
        if receipt.get("corpus")!=proof:raise ValueError("Training membership receipt drift")
        seal_sha=None
        if a.phase=="confirmation":
            seal=exact_json(a.selection_seal,a.selection_seal_sha256,1024*1024)
            seal_sha=verify_confirmation_seal(seal,a.artifact_sha256,proof["unopened_test_sha256"],arm_id=a.arm,source_commit=source,sampler=a.sampler)
        elif a.selection_seal or a.selection_seal_sha256:raise ValueError("Unexpected confirmation seal for validation")
        ref_path,common=common_reference(a.data,a.checksums_sha256)
        own=bind_owned_best_checkpoint(common,run,a.run_sha256,a.artifact_sha256)
        ix=run/"state-index.json";_owned_file(ix);index=_read_json(ix)
        if set(index)!={"latest","best"}:raise ValueError("Exact owned state index required")
        p=index["best"];_validate_pointer(p,rid);_validate_pointer(index["latest"],rid)
        if p["sha256"]!=a.artifact_sha256 or p["step"]<1 or index["latest"]["step"]<p["step"]:raise ValueError("Selected checkpoint pointer mismatch")
        path=run/p["file"];held=_owned_file(path)
        with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),"rb") as fd:
            s=os.fstat(fd.fileno())
            if (s.st_dev,s.st_ino,s.st_size)!=(held.st_dev,held.st_ino,held.st_size):raise ValueError("Selected state replaced")
            h=hashlib.sha256()
            for part in iter(lambda:fd.read(1024*1024),b""):h.update(part)
            if h.hexdigest()!=a.artifact_sha256:raise ValueError("Selected state hash drift")
            fd.seek(0);state=torch.load(fd,map_location="cpu",weights_only=True)
        if state.get("identity")!=rid or state.get("step")!=p["step"]:raise ValueError("Selected state mismatch")
        model=CompoundTransformer(**c["model"]);model.load_state_dict(state["model"],strict=True);del state
        if model.parameter_count()!=parameters:raise ValueError("Model parameter drift")
        model.to("cuda").eval()
        if not all(q.device.type=="cuda" for q in model.parameters()):raise ValueError("Model residency unavailable")
        # Durable explicit intent before opening heldout. No overwrite/retry of
        # same directory; external native scheduler owns immutable job roster.
        out.mkdir(mode=0o700,parents=False,exist_ok=False)
        manifest=dict(schema="rtttl-private-compound-evaluation-v1",identity=ids,arm=a.arm,source_commit=source,training_source_commit=receipt["source_commit"],
            run_sha256=a.run_sha256,artifact_sha256=a.artifact_sha256,checksums_sha256=a.checksums_sha256,selection_seal_sha256=seal_sha,
            selected_split_sha256=proof["unopened_test_sha256"] if a.phase=="confirmation" else proof["verified"]["val.jsonl"],reference_sha256=digest(own),
            guard_terminal_verified=False,all_candidates_withheld=True,release_authorized=False,status="in_progress")
        _atomic_json(out/"intent.json",manifest)
        songs=verified_final_test(a.data,proof) if a.phase=="confirmation" else val
        predictive=evaluate_matched(model,songs,representation="compound",device="cuda")
        rows=[]
        fd=os.open(out/"attempts.jsonl",os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,"w") as stream:
            for item in roster:
                row=evaluate_attempt(item,identity=ids,arm=a.arm,source_commit=source,artifact_sha256=a.artifact_sha256,selection_seal_sha256=seal_sha,
                    sample=lambda **kw:sample_compound(model,device="cuda",**kw),screen=lambda song:screen_local(song,ref_path,own))
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
                if row["status"]!="measured":break
        result=summarize_attempts(rows,roster,own,a.artifact_sha256)
        manifest.update(predictive=predictive,summary=result,status="complete" if result["fully_measured"] else "incomplete",attempts_sha256=sha_file(out/"attempts.jsonl"))
        _atomic_json(out/"terminal-provisional.json",manifest)
        print(json.dumps(dict(status=manifest["status"],receipt_sha256=sha_file(out/"terminal-provisional.json"),guard_terminal_verified=False,release_authorized=False)))
        return 0 if result["fully_measured"] else 2

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--arm",choices="DEF",required=True);p.add_argument("--phase",choices=("validation","confirmation"),required=True);p.add_argument("--sampler",choices=tuple(CONTROLS),required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    for k in ("run","data","output","selection-seal"):p.add_argument("--"+k,type=Path)
    for k in ("run-sha256","artifact-sha256","checksums-sha256","selection-seal-sha256"):p.add_argument("--"+k)
    a=p.parse_args()
    if a.plan:
        print(json.dumps(dict(status="plan-only",arm=a.arm,phase=a.phase,sampler=a.sampler,suite="fixed",attempts=len(prompts(a.phase,"fixed")),protocol_sha256=protocol_sha(),external_guard_required=True,selection_seal_required=a.phase=="confirmation",actual_dispatch=False,release_authorized=False)));return 0
    if not all((a.run,a.data,a.output)) or not all(isinstance(x,str) and SHA.fullmatch(x) for x in (a.run_sha256,a.artifact_sha256,a.checksums_sha256)):p.error("Exact reviewed run/corpus/artifact and private output required")
    if a.phase=="confirmation" and (not a.selection_seal or not isinstance(a.selection_seal_sha256,str) or not SHA.fullmatch(a.selection_seal_sha256)):p.error("Exact pre-final independent seal required")
    try:return execute(a)
    except (ValueError,OSError,RuntimeError):print(json.dumps(dict(status="withheld",reason="native-identity-or-evidence-unavailable",release_authorized=False)));return 2
if __name__=="__main__":sys.exit(main())
