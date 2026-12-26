#!/usr/bin/env python3
"""Machine-readable source-only RTTTL V2 experiment roster (no dispatch)."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import protocol_sha,prompts,digest,sha_file
def plan():
    base=json.loads((ROOT/"configs/v1-production-baseline.json").read_text())
    source=json.loads((ROOT/"configs/v1_sampler_comparison.json").read_text())
    jobs=[]
    for sampler in ("fixed","guarded"):
        jobs.append(dict(id="A-historical-"+sampler,arm="A",backend="pytorch-cuda-local-reference",task="historical replication",
            phase="historical",suite="fixed",sampler=sampler,attempts=100,required=["exact V1 safetensors/config/tokenizer","verified common reference or exact historical data","reviewed CUDA watchdog"],historical_checkpoint_equivalence_required=True))
    for phase in ("validation","confirmation"):
        for suite,samplers in (("fixed",("grammar","fixed","guarded")),("studio",("grammar","fixed","guarded")),("shipped",("guarded",))):
            for sampler in samplers:
                count=len(prompts(phase,suite))
                jobs.append(dict(id=f"AB-{phase}-{suite}-{sampler}",arm="A/B",backend="Node-WASM reference (not browser)",
                    sources=source["source_pins"],phase=phase,suite=suite,sampler=sampler,
                    prompt_pairs=count,attempts_per_arm=count*(4 if suite=="shipped" else 1),
                    paired_seed_scope="batch cluster" if suite=="shipped" else "seed prompt",
                    required=["exact V1 ONNX and tokenizer","both frozen local sampler dependency closures","external native watchdog","separate novelty evidence"]+(["sealed final confirmation adapter not admitted yet"] if phase=="confirmation" else [])))
    for arm,config in (("C","v1_release_job_2m.json"),("D","compound_job_2m.json"),("E","compound_job_5m.json"),("F","compound_job_15m.json")):
        c=json.loads((ROOT/"configs"/config).read_text())
        jobs.append(dict(id=arm+"-screen-pilot",arm=arm,task="fresh training on verified release corpus",backend="CUDA-only",config=config,
            config_sha256=digest(c),config_file_sha256=sha_file(ROOT/"configs"/config),seed=c["seed"],pilot_updates=200,
            full_schedule_preserved=True,minimum_real_families=c["minimum_real_families"],required=["exact eligible family split and checked checksum receipt","native CUDA smoke","sole external watchdog and source pin"]))
    jobs.extend([
        dict(id="G-scale",arm="G",status="conditional",required=["safe measured smaller pilot","adequate eligible corpus","32M exact architecture candidate and reviewed guard"]),
        dict(id="H-editor",arm="H",status="blocked",backend="CUDA-only",config="editor_job_5m.json",config_file_sha256=sha_file(ROOT/"configs"/"editor_job_5m.json"),parameters=4900144,pilot_updates=200,required=["100 independently retained real pitched TRAINING families","exact native CUDA and separately reviewed editor-specific FP16 optimizer proof","sole external watchdog and source pin","fixed corruption validation distinct from acoustic accuracy","real aligned acoustic test before any acoustic claim"]),
        dict(id="release-comparison",status="blocked",required=["actual V1 original browser sampler and V2 browser export","full matched event context, novelty, locked editing and latency checks","valid source/weights/rights","sealed confirmation; no retuning after opening"]),
    ])
    return dict(schema="rtttl-v2-experiment-plan-v1",status="plan-only",protocol_sha256=protocol_sha(),
        baseline_source_commit=base["source_commit"],baseline_model=base["manifest"]["modelSha256"],
        baseline_source_weights=base["manifest"]["sourceWeightsSha256"],baseline_tokenizer=base["manifest"]["tokenizerSha256"],
        source_pins=source["source_pins"],jobs=jobs,actual_dispatch=False,actual_measurements=False,release_authorized=False,
        constraints=["Athena-only actual CUDA under separately reviewed external watchdog","validation only selection","report actual original events and separately equal-time results","no inference/training without all exact inputs","no final-test open by planning","no source music or generated notes in public data"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",action="store_true",required=True);p.parse_args()
    print(json.dumps(plan(),indent=2))
