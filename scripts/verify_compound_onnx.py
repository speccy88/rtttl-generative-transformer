#!/usr/bin/env python3
"""Run actual synthetic tensor export/parity only. Never load or render melodies."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture-only",action="store_true",required=True)
    args=p.parse_args()
    import torch
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.compound_onnx import export_graphs,verify_parity,write_candidate_manifest
    torch.set_num_threads(1);torch.manual_seed(20261226)
    model=CompoundTransformer(context_events=8,d_model=16,n_layers=1,n_heads=2,dropout=0)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"graphs"
        export_graphs(model,out);proof=verify_parity(model,out)
        manifest=write_candidate_manifest(model,out,proof,fixture_only=True)
        print(json.dumps(manifest,indent=2))
if __name__=="__main__":main()
