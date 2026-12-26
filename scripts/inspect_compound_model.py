#!/usr/bin/env python3
"""Read exact source-only V2 architecture/parameter count; no model or data loads."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.compound_tokenizer import CompoundTokenizer
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    args=p.parse_args()
    c=json.loads(args.config.read_text())
    if set(c)!={"schema","context_events","d_model","n_layers","n_heads","dropout"} or c.pop("schema")!="rtttl-compound-model-config-v2.0":
        p.error("Invalid versioned compound model config")
    # Count from actual random initialized model shape, not an estimate.
    from rtttl_gen.compound_model import CompoundTransformer
    model=CompoundTransformer(**c)
    print(json.dumps({"architecture":"compound-v2","configuration":model.config,
        "parameter_count":model.parameter_count(),"trainable_count":model.parameter_count(True),
        "tokenizer":CompoundTokenizer().to_dict(),"trained":False,"actual_inference":False},indent=2))
if __name__=="__main__":main()
