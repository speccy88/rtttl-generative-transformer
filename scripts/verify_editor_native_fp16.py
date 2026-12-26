#!/usr/bin/env python3
"""Explicit numeric editor native FP16 smoke; run only in reviewed external watchdog."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import clean_source_commit
def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true");mode.add_argument("--execute",action="store_true")
    a=p.parse_args()
    if a.plan:
        print(json.dumps({"status":"plan-only","cuda_required":True,"torch":"2.13.0+cu126","cuda":"12.6","compute":[7,5],"external_watchdog_required":True,"actual_dispatch":False,"arm":"H","prior_native_proofs_required":True}))
        return 0
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    commit=clean_source_commit(ROOT)
    tree=subprocess.check_output(["git","rev-parse","HEAD^{tree}"],cwd=ROOT,text=True).strip()
    from rtttl_gen.editor_native_fp16_smoke import run_editor_native_fp16
    try:report=run_editor_native_fp16(source_commit=commit,source_tree=tree)
    except RuntimeError as e:
        print(json.dumps({"status":"withheld","reason":str(e)[:180],"actual_native_proof":False}))
        return 2
    print(json.dumps(report,indent=2,allow_nan=False));return 0
if __name__=="__main__":sys.exit(main())
