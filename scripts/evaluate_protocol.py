#!/usr/bin/env python3
"""Versioned private comparison runner. Plan mode is CPU/model/data free."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import (CONTROLS, SHA, clean_source_commit, digest, paired_delta, prompts,
    protocol, protocol_sha, sha_file, summarize, verified_split, verify_confirmation_seal)


def load_arm(directory, spec, device):
    # Explicit local immutable artifacts only; no downloaded code/model loader.
    import torch
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.training import load_checkpoint, select_device
    if spec["kind"]=="safetensors":
        from safetensors.torch import load_model
        if set(spec)!= {"kind","weights_sha256","tokenizer_sha256","config_sha256"}:
            raise ValueError("Exact safetensors artifact closure required")
        for filename,key in (("model.safetensors","weights_sha256"),("tokenizer.json","tokenizer_sha256"),("config.json","config_sha256")):
            if sha_file(directory/filename)!=spec[key]:
                raise ValueError("Local artifact identity mismatch: "+filename)
        tokenizer=EventTokenizer.from_dict(json.loads((directory/"tokenizer.json").read_text()))
        config=json.loads((directory/"config.json").read_text())
        if config["vocab_size"]!=tokenizer.vocab_size:
            raise ValueError("Vocabulary mismatch")
        model=TransformerLM(**config)
        load_model(model,str(directory/"model.safetensors"),strict=True,device="cpu")
        model.to(select_device(device)).eval()
        return model,tokenizer,None
    if spec["kind"]=="trusted-local-checkpoint":
        if set(spec)!= {"kind","weights_sha256"} or sha_file(directory)!=spec["weights_sha256"]:
            raise ValueError("Exact trusted local checkpoint required")
        return load_checkpoint(directory,select_device(device))
    raise ValueError("Unsupported model adapter")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("historical","validation","confirmation"),required=True)
    p.add_argument("--suite",choices=("fixed","studio","shipped"),required=True)
    p.add_argument("--sampler",choices=tuple(CONTROLS),required=True)
    p.add_argument("--plan",action="store_true")
    p.add_argument("--arm",help="Exact candidate identifier")
    p.add_argument("--model",type=Path)
    p.add_argument("--artifact-spec",type=Path,help="Local exact model artifact specification")
    p.add_argument("--data",type=Path,help="Exact authorized common evaluation dataset; ownership and rights reviewed separately")
    p.add_argument("--data-spec",type=Path,help="Frozen authorized split hash receipt")
    p.add_argument("--selection-seal",type=Path)
    p.add_argument("--device",choices=("cpu","cuda","mps"))
    p.add_argument("--output",type=Path)
    p.add_argument("--novelty-checksums-sha256",help="Optional exact approved common release-reference checksum receipt; no own-training claim")
    p.add_argument("--compare",type=Path,help="Comparator's private sanitized attempt JSONL; exact roster and settings required")
    args=p.parse_args(argv)
    roster=prompts(args.phase,args.suite)
    identity=dict(protocol_sha256=protocol_sha(),phase=args.phase,suite=args.suite,sampler=args.sampler,
                  roster_sha256=digest(roster),settings=CONTROLS[args.sampler])
    if args.plan:
        print(json.dumps(dict(status="plan-only",identity=identity,attempts=len(roster),protocol=protocol(),
               browser_execution_required=args.suite=="shipped"),indent=2))
        return 0
    if args.suite=="shipped":
        p.error("Shipped browser sampler requires the exact separate browser adapter; Python cannot stand in for it")
    if not all((args.arm,args.model,args.artifact_spec,args.data,args.data_spec,args.device,args.output)):
        p.error("Execution requires arm, local model, artifact/data specs, authorized data, explicit device and new private output directory")
    source_commit=clean_source_commit(ROOT)
    spec=json.loads(args.artifact_spec.read_text())
    if not isinstance(spec,dict) or not all(isinstance(v,str) and SHA.fullmatch(v) for k,v in spec.items() if k!="kind"):
        p.error("Invalid exact artifact closure")
    data_spec=json.loads(args.data_spec.read_text())
    split="final-test" if args.phase=="confirmation" else "validation"
    if args.phase=="confirmation":
        if not args.selection_seal:p.error("Confirmation requires prior selection seal")
        seal_sha=verify_confirmation_seal(json.loads(args.selection_seal.read_text()),digest(spec),data_spec.get("test.jsonl"),arm_id=args.arm,source_commit=source_commit,sampler=args.sampler)
    else:
        if args.selection_seal:p.error("Confirmation seal is not for development")
        seal_sha=None
    verified=verified_split(args.data,data_spec,split)
    # Private directory must be new, outside the tracked project. Never write
    # model-generated note strings, raw trace, or audio in this runner.
    out=args.output.resolve()
    if out.is_relative_to(ROOT):p.error("Use a new private output directory outside source tree")
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    from rtttl_gen.generation import generate_tokens
    from rtttl_gen.dataset import load_records
    from rtttl_gen.rtttl import song_from_dict
    from rtttl_gen.evaluation import degeneracy_flags, validate_song, repetition_statistics, predictive_metrics
    from rtttl_gen.similarity import SimilarityIndex
    import torch
    torch.set_num_threads(2)
    model,tokenizer,checkpoint=load_arm(args.model,spec,args.device)
    actual_context=(checkpoint or {}).get("model_config",{}).get("context_length") or (checkpoint or {}).get("config",{}).get("data",{}).get("context_length") or getattr(model,"context_length",None) or getattr(model,"config",{}).get("context_length",None)
    if not isinstance(actual_context,int):raise ValueError("Model context unverified")
    train=load_records(args.data/"train.jsonl")
    if not train:raise ValueError("Common reference is empty; comparison unavailable")
    idx=SimilarityIndex([song_from_dict(r["song"]) for r in train],ids=[str(r["id"]) for r in train])
    # A common reference is not necessarily this model's actual train roster.
    own_reference=checkpoint is not None and checkpoint.get("dataset_sha256",{}).get("train.jsonl")==verified["train.jsonl"] and not checkpoint.get("config",{}).get("data",{}).get("max_train_songs")
    heldout=[song_from_dict(r["song"]) for r in load_records(args.data/("test.jsonl" if split=="final-test" else "val.jsonl"))]
    metrics=predictive_metrics(model,tokenizer,heldout,actual_context,args.device)
    reference_path=reference=None
    if args.novelty_checksums_sha256:
        from rtttl_gen.novelty_gate import common_reference,screen_local
        reference_path,reference=common_reference(args.data,args.novelty_checksums_sha256)
        if reference["train_sha256"]!=verified["train.jsonl"]:
            raise ValueError("Common reference differs from frozen evaluation scope")
    manifest=dict(identity=identity,source_commit=source_commit,artifact_spec=spec,artifact_spec_sha256=digest(spec),arm=args.arm,
        verified_split=verified,selection_seal_sha256=seal_sha,own_training_reference_verified=own_reference,
        runtime=dict(device=args.device,torch=torch.__version__,python=platform.python_version()),
        novelty_scope="common-reference" if reference else "unavailable",novelty_reference_sha256=digest(reference) if reference else None,
        parameters=sum(v.numel() for v in model.parameters()) if hasattr(model,"parameters") else None,
        context_length=actual_context,predictive=metrics,status="in_progress")
    def write_manifest():
        tmp=out/"manifest.tmp"
        tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
        tmp.replace(out/"manifest.json")
    write_manifest()
    rows=[]
    with (out/"attempts.jsonl").open("x",encoding="utf-8") as stream:
        for item in roster:
            started=time.perf_counter()
            row=dict(id=item["id"],seed=item["seed"],identity_sha256=digest(identity),
                status="infrastructure_failure",valid=None,timed_out=None,degenerate=None,forced_eos=None,
                exact_training_match=None,common_reference_exact_match=None)
            output=None
            try:
                output=generate_tokens(model,tokenizer,**item["settings"],**CONTROLS[args.sampler],seed=item["seed"],device=args.device)
                try:
                    song=tokenizer.decode(output["token_ids"])
                    valid,_,_=validate_song(song)
                except (ValueError,TypeError,IndexError):
                    row.update(status="measured",valid=False,timed_out=False,forced_eos=bool(output["forced_eos"]))
                    song=None
                    valid=False
                if song is not None:
                    row.update(status="measured",valid=valid,timed_out=False,forced_eos=bool(output["forced_eos"]),
                        degenerate=bool(degeneracy_flags(song,item["settings"]["min_events"])),
                        event_count=len(song.events),repetition=repetition_statistics(song),
                        repetition_interventions=output["repetition_interventions"])
                if valid and train:
                    similar=idx.nearest(song)
                    row["common_reference_exact_match"]=similar["exact_event_match"]
                    row["common_reference_transposition_match"]=similar["transposition_match"]
                    row["common_reference_similarity"]=similar["score"]
                    if own_reference:row["exact_training_match"]=similar["exact_event_match"]
                    if reference is not None:
                        try:row["novelty"]=screen_local(song,reference_path,reference)
                        except (ValueError,OSError):row["novelty_status"]="reference-unavailable-or-bound-exceeded"
            except Exception:
                # Never conflate runtime/grader failures with model invalidity.
                # Preserve observation and stop; outer queue owns watchdog.
                row.update(status="infrastructure_failure",valid=None,timed_out=None,degenerate=None,forced_eos=None)
            finally:
                if "output" in locals():del output
                if "song" in locals():del song
            row["elapsed_seconds"]=time.perf_counter()-started
            rows.append(row);stream.write(json.dumps(row,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
            if row["status"]!="measured":break
    manifest["summary"]=summarize(rows,roster)
    if args.compare:
        other_manifest=json.loads((args.compare.parent/"manifest.json").read_text())
        other_identity=other_manifest["identity"]
        if other_identity!=identity or other_manifest["verified_split"]!=verified or other_manifest.get("runtime")!=manifest["runtime"]:
            raise ValueError("Comparison scope mismatch")
        other=[json.loads(line) for line in args.compare.read_text().splitlines()]
        if any(r.get("identity_sha256")!=digest(identity) for r in other):
            raise ValueError("Comparator attempt identity mismatch")
        manifest["paired_delta"]=paired_delta(rows,other,roster)
    manifest["status"]="complete" if manifest["summary"]["complete"] else "incomplete"
    write_manifest()
    with (out/"metrics.csv").open("x",newline="") as f:
        w=csv.writer(f);w.writerow(["arm","status","expected","attempted","measured","primary_failure_rate"])
        w.writerow([args.arm,manifest["status"],*[manifest["summary"][k] for k in ("expected","attempted","measured","primary_failure_rate")]])
    (out/"report.md").write_text("# Private RTTTL protocol result\n\n"+json.dumps(manifest["summary"],indent=2)+"\n")
    print(json.dumps({"status":manifest["status"],"summary":manifest["summary"]},indent=2))
    return 0 if manifest["status"]=="complete" else 2

if __name__=="__main__":
    sys.exit(main())
