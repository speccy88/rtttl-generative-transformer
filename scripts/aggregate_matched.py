#!/usr/bin/env python3
"""Read-only private matched-validation report from pinned provisional and terminal receipts."""
from pathlib import Path
import argparse
import json
import math
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import SHA,digest
from rtttl_gen.matched_protocol import PROTOCOL_SHA256
from prepare_athena_jobs import JOBS,SM75_TORCH,exact_json

def _sha(v):return isinstance(v,str) and bool(SHA.fullmatch(v))
def _finite(v):return type(v) in (int,float) and math.isfinite(v) and v>=0

def validate(arm,row,terminal,receipt_sha):
    _,_,config_file,params=next(x for x in JOBS if x[0]==arm)
    config=json.loads((ROOT/"configs"/config_file).read_text())
    if not isinstance(row,dict) or row.get("schema")!="rtttl-matched-validation-receipt-v1" or row.get("phase")!="validation" or row.get("arm")!=arm or row.get("parameters")!=params or row.get("config_sha256")!=digest(config):
        raise ValueError("Arm/config/phase mismatch")
    if not all(_sha(row.get(k)) for k in ("run_sha256","artifact_sha256","checksums_sha256","validation_sha256","train_sha256")) or not all(isinstance(row.get(k),str) and re.fullmatch(r"[a-f0-9]{40}",row[k]) for k in ("source_commit","training_source_commit")):
        raise ValueError("Receipt provenance incomplete")
    if row.get("guard_terminal_verified") is not False or row.get("final_test_opened") is not False or not _finite(row.get("evaluation_seconds")) or row["evaluation_seconds"]<=0 or any(type(row.get(k)) is not int or row[k]<1 for k in ("selected_step","selected_events_seen")):
        raise ValueError("Provisional metadata invalid")
    e=row.get("evaluation_runtime",{});t=row.get("training_runtime",{})
    if e.get("actual_device")!="cuda" or e.get("precision")!="fp32" or any(e.get(k)!=v or t.get(k)!=v for k,v in (("torch",SM75_TORCH),("cuda","12.6"),("compute",[7,5]))) or not isinstance(e.get("device_name"),str) or e["device_name"]!=t.get("device_name"):
        raise ValueError("Native runtime identity mismatch")
    m=row.get("metrics",{})
    if m.get("representation")!=("v1" if arm=="C" else "compound") or m.get("protocol_sha256")!=PROTOCOL_SHA256 or m.get("generated_output") is not False or m.get("release_authorized") is not False or any(type(m.get(k)) is not int or m[k]<1 for k in ("events","endings","windows")) or not m["endings"]<=m["windows"]<=m["events"]:
        raise ValueError("Matched metric layout mismatch")
    if any(not _finite(m.get(k)) for k in ("raw_joint_nll_nats","legal_joint_nll_nats","raw_bits_per_event","legal_bits_per_event","extra_illegal_mass_penalty_bits_per_event")) or m["legal_joint_nll_nats"]>m["raw_joint_nll_nats"]+1e-5:
        raise ValueError("Malformed likelihood")
    n=m["events"]*math.log(2)
    for key,expected in (("raw_bits_per_event",m["raw_joint_nll_nats"]/n),("legal_bits_per_event",m["legal_joint_nll_nats"]/n),("extra_illegal_mass_penalty_bits_per_event",max(0,m["raw_joint_nll_nats"]-m["legal_joint_nll_nats"])/n)):
        if not math.isclose(m[key],expected,rel_tol=1e-8,abs_tol=1e-9):raise ValueError("Metric denominator mismatch")
    if arm!="C" and not math.isclose(m["raw_joint_nll_nats"],m["legal_joint_nll_nats"],rel_tol=1e-8,abs_tol=1e-9):raise ValueError("Compound legal partition mismatch")
    # Proposed independent queue schema; never inferred from provisional.
    if not isinstance(terminal,dict) or terminal.get("status")!="verified-owned-matched-validation-terminal" or terminal.get("provisional_sha256")!=receipt_sha or terminal.get("scope_absent") is not True or terminal.get("cgroup_absent") is not True or type(terminal.get("global_swapout_delta")) is not int or terminal["global_swapout_delta"]!=0 or type(terminal.get("exit_status")) is not int or terminal["exit_status"]!=0 or terminal.get("watchdog_breach") is not False or not isinstance(terminal.get("invocation_id"),str) or not re.fullmatch(r"[a-f0-9]{32}",terminal["invocation_id"]) or not isinstance(terminal.get("unit"),str) or not re.fullmatch(r"rtttl-v2-matched-[a-z0-9-]+\.service",terminal["unit"]):
        raise ValueError("Independent actual terminal missing or unsafe")
    return row

def aggregate(entries):
    # Exact pins supplied independently; absent arms stay visibly missing.
    results={};errors={}
    for arm in "CDEF":
        if arm not in entries:errors[arm]="missing";continue
        x=entries[arm]
        try:
            if set(x)!={"receipt","receipt_sha256","terminal","terminal_sha256"}:raise ValueError("Invalid supplied receipt pins")
            row=exact_json(x["receipt"],x["receipt_sha256"],1024*1024)
            term=exact_json(x["terminal"],x["terminal_sha256"],1024*1024)
            results[arm]=validate(arm,row,term,x["receipt_sha256"])
        except (ValueError,OSError,KeyError,TypeError,AttributeError):
            errors[arm]="withheld-invalid-or-unverified-receipt"
    if set(entries)-set("CDEF"):raise ValueError("Unknown arm")
    comparisons={}
    for arm,row in results.items():
        if arm=="C" or "C" not in results:continue
        base=results["C"]
        same_scope=all(row[k]==base[k] for k in ("source_commit","training_source_commit","checksums_sha256","validation_sha256","train_sha256","training_runtime","evaluation_runtime")) and all(row["metrics"][k]==base["metrics"][k] for k in ("events","endings","windows","protocol_sha256"))
        exposure_equal=row["selected_events_seen"]==base["selected_events_seen"]
        comparisons[arm]=dict(matched_evaluation_scope=same_scope,equal_committed_training_event_exposure=exposure_equal,
            same_optimizer_updates=row["selected_step"]==base["selected_step"],
            descriptive_raw_bits_delta_vs_C=row["metrics"]["raw_bits_per_event"]-base["metrics"]["raw_bits_per_event"] if same_scope and exposure_equal else None,
            descriptive_legal_bits_delta_vs_C=row["metrics"]["legal_bits_per_event"]-base["metrics"]["legal_bits_per_event"] if same_scope and exposure_equal else None)
    return dict(schema="rtttl-matched-private-comparison-v1",scope="validation-only",complete=len(results)==4,arms=results,withheld=errors,comparisons=comparisons,
        ranking_authorized=False,release_authorized=False,final_test_opened=False,
        limitations=["Single training seed; no significance claim","Selected checkpoint exposure may differ; no equal-exposure delta unless exact","Elapsed evaluation time excludes training; no equal-time training claim","Native training objective and generation quality not substituted for matched likelihood"])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--sha256",required=True)
    a=p.parse_args();entries=exact_json(a.input,a.sha256,1024*1024)
    print(json.dumps(aggregate(entries),indent=2,allow_nan=False))
if __name__=="__main__":main()
