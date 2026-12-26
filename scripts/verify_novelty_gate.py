#!/usr/bin/env python3
"""Verify private exact novelty attempt receipts; no generation or deployment."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import prompts,sha_file,SHA,verify_confirmation_seal,protocol_sha
from rtttl_gen.novelty_gate import common_reference,bind_owned_best_checkpoint,novelty_gate
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","own-run","attempts","selection-seal"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("checksums-sha256","own-run-receipt-sha256","artifact-sha256","attempts-sha256","source-commit","arm-id"):p.add_argument("--"+k,required=True)
    p.add_argument("--suite",choices=("fixed","studio"),required=True)
    p.add_argument("--sampler",choices=("grammar","fixed","guarded"),required=True)
    a=p.parse_args()
    if not isinstance(a.attempts_sha256,str) or not SHA.fullmatch(a.attempts_sha256) or a.attempts.stat().st_size>32*1024*1024 or a.attempts.is_symlink() or sha_file(a.attempts)!=a.attempts_sha256:
        p.error("Private attempt receipt identity mismatch")
    # Confirmation metadata binds test hash only. Do not open test content.
    _,ref=common_reference(a.data,a.checksums_sha256)
    metadata=json.loads((a.data/"checksums.json").read_text())
    seal=json.loads(a.selection_seal.read_text())
    seal_sha=verify_confirmation_seal(seal,a.artifact_sha256,metadata["test.jsonl"],arm_id=a.arm_id,source_commit=a.source_commit,sampler=a.sampler)
    own=bind_owned_best_checkpoint(ref,a.own_run,a.own_run_receipt_sha256,a.artifact_sha256)
    expected=prompts("confirmation",a.suite)
    rows=[]
    for line in a.attempts.read_text().splitlines():
        r=json.loads(line)
        if (r.get("source_commit")!=a.source_commit or r.get("artifact_sha256")!=a.artifact_sha256 or r.get("selection_seal_sha256")!=seal_sha
            or r.get("protocol_sha256")!=protocol_sha() or r.get("suite")!=a.suite or r.get("sampler")!=a.sampler or r.get("arm_id")!=a.arm_id):
            p.error("Attempt receipt does not match frozen final evaluation identity")
        rows.append(r)
    result=novelty_gate(rows,[x["id"] for x in expected],own,a.artifact_sha256)
    print(json.dumps(result,indent=2));return 0 if result["novelty_gate_pass"] else 2
if __name__=="__main__":sys.exit(main())
