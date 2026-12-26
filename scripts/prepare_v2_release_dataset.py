#!/usr/bin/env python3
"""Prepare local exact rights-approved V2 inputs. Never fetch sources."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rtttl_gen.v2_ingest import prepare_release
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--review",required=True)
p.add_argument("--review-sha256",required=True)
p.add_argument("--input-root",required=True)
p.add_argument("--output",required=True,help="new private directory, outside tracked files")
p.add_argument("--seed",type=int,default=42)
p.add_argument("--fixture-only",action="store_true",help="explicit non-release synthetic fixture test; never a research training dataset")
a=p.parse_args()
print(json.dumps(prepare_release(a.review,a.review_sha256,a.input_root,a.output,a.seed,a.fixture_only),indent=2))
