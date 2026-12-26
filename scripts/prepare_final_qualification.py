#!/usr/bin/env python3
"""Private final qualification roster. Metadata only, cannot open final melodies or release."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import SHA,protocol_sha,protocol,prompts,digest
from prepare_athena_jobs import exact_json
from aggregate_matched import aggregate

def valid_sha(x):return isinstance(x,str) and bool(SHA.fullmatch(x))

def plan(*,checksums=None,checksums_sha256=None,summary=None,selection=None,selection_sha256=None):
    blockers=[];selected=None
    if not isinstance(checksums,dict) or not valid_sha(checksums_sha256) or not all(valid_sha(checksums.get(k)) for k in ("train.jsonl","val.jsonl","test.jsonl")):
        blockers.append("exact-reviewed-release-corpus-checksum-receipt")
    if not isinstance(summary,dict) or summary.get("schema")!="rtttl-matched-private-comparison-v1" or summary.get("complete") is not True or set(summary.get("arms",{}))!=set("CDEF"):
        blockers.append("all-four-guarded-validation-receipts")
    else:
        rows=summary["arms"]
        if not isinstance(checksums,dict) or any(r.get("checksums_sha256")!=checksums_sha256 or r.get("train_sha256")!=checksums.get("train.jsonl") or r.get("validation_sha256")!=checksums.get("val.jsonl") for r in rows.values()):
            blockers.append("matched-exact-validation-corpus")
        if not all(x.get("matched_evaluation_scope") is True for x in summary.get("comparisons",{}).values()) or set(summary.get("comparisons",{}))!=set("DEF"):
            blockers.append("matched-validation-protocol-and-runtime")
    if not blockers and isinstance(selection,dict) and valid_sha(selection_sha256):
        # Explicit independently reviewed choice: no automatic selection by NLL.
        required={"schema","arm","artifact_sha256","run_sha256","validation_summary_sha256","checksums_sha256","protocol_sha256","rule"}
        a=selection.get("arm")
        if set(selection)==required and selection["schema"]=="rtttl-validation-review-choice-v1" and a in rows and selection["artifact_sha256"]==rows[a]["artifact_sha256"] and selection["run_sha256"]==rows[a]["run_sha256"] and selection["validation_summary_sha256"]==digest(summary) and selection["checksums_sha256"]==checksums_sha256 and selection["protocol_sha256"]==protocol_sha() and selection["rule"]=="independently-reviewed-validation-only-before-final":
            selected=dict(arm=a,artifact_sha256=selection["artifact_sha256"],run_sha256=selection["run_sha256"],selection_receipt_sha256=selection_sha256,unopened_test_sha256=checksums["test.jsonl"])
    if selected is None:blockers.append("explicit-review-choice-bound-to-exact-validation-results")
    # These gaps describe actual missing integration/measurement. A caller
    # cannot set booleans in arbitrary JSON to waive them.
    blockers.extend(["actual-guarded-A-B-final-pair-and-browser-provider-evidence",
        "actual-matched-heldout-compound-fixed-suite-and-missing-studio-shipped-adapters",
        "own-training-novelty-and-independent-rights-review",
        "actual-export-identity-and-browser-provider-qualification",
        "full-editor-lock-and-separate-aligned-acoustic-evidence",
        "actual-latency-memory-and-blind-preference-evidence"])
    jobs=[]
    for suite,samplers in (("fixed",("grammar","fixed","guarded")),("studio",("grammar","fixed","guarded")),("shipped",("guarded",))):
        roster=prompts("confirmation",suite)
        for sampler in samplers:
            jobs.append(dict(suite=suite,sampler=sampler,phase="confirmation",paired_prompt_count=len(roster),attempts_per_arm=len(roster)*(4 if suite=="shipped" else 1),
                roster_sha256=digest(roster),cluster_unit="batch" if suite=="shipped" else "seed-prompt",arms=["A","B",selected["arm"] if selected else "selected-V2"],status="blocked",actual_dispatch=False))
    return dict(schema="rtttl-final-qualification-plan-v1",status="blocked",selection_metadata=selected,protocol_sha256=protocol_sha(),
        blockers=blockers,confirmation_jobs=jobs,decision_thresholds=protocol()["decision"],
        selection_seal_issued=False,final_test_opened=False,actual_dispatch=False,release_authorized=False,
        scope="private metadata only; no final selection authority or fabricated evidence")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",action="store_true",required=True)
    for name in ("checksums","validation-index","selection"):p.add_argument("--"+name,type=Path);p.add_argument("--"+name+"-sha256")
    a=p.parse_args()
    def optional(path,sha):
        return exact_json(path,sha,1024*1024) if path is not None or sha is not None else None
    checks=optional(a.checksums,a.checksums_sha256)
    index=optional(a.validation_index,a.validation_index_sha256)
    selection=optional(a.selection,a.selection_sha256)
    summary=aggregate(index) if index is not None else None
    print(json.dumps(plan(checksums=checks,checksums_sha256=a.checksums_sha256,summary=summary,selection=selection,selection_sha256=a.selection_sha256),indent=2,allow_nan=False))
if __name__=="__main__":main()
