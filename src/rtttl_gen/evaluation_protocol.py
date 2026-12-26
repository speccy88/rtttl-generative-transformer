"""Frozen V2 comparison design and fail-closed evidence aggregation.

Pure standard-library helpers; importing this file neither opens data nor runs
generation. No note sequences or source titles belong in comparison receipts.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess

SCHEMA = "rtttl-evaluation-protocol-v2.1"
SEEDS = {"historical": range(1000, 1100), "validation": range(20000, 20120),
         "confirmation": range(30000, 31080)}
CONTROLS = {
    "grammar": dict(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
                    repetition_window=16, max_pitch_run=0, max_motif_repeats=0, max_motif_length=16),
    "fixed": dict(temperature=.8, top_k=20, top_p=.95, repetition_penalty=1.0,
                  repetition_window=16, max_pitch_run=0, max_motif_repeats=0, max_motif_length=16),
    "guarded": dict(temperature=.8, top_k=20, top_p=.95, repetition_penalty=1.2,
                    repetition_window=16, max_pitch_run=4, max_motif_repeats=3, max_motif_length=16),
}
STUDIO_DEFAULT = dict(profile="mixed", minEvents=16, maxEvents=48, numSongs=4,
    temperature=.85, topK=20, topP=.95, repetitionPenalty=1.2, repetitionWindow=16,
    maxPitchRun=4, maxMotifRepeats=3, maxMotifLength=16, backend="auto",
    bpm=None, tonic=None, mode=None, titleGeneration=False)
GUIDES = ("pop-hook", "chiptune", "cinematic", "dance", "lullaby", None)
KEYS = ("C","C#","D","D#","E","F","F#","G","G#","A","A#","B")
SHA = re.compile(r"^[a-f0-9]{64}$")
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 7262026

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verified_split(data, expected, split):
    """Only open train/tokenizer and the selected split; never test during dev."""
    if split not in ("validation", "final-test"):
        raise ValueError("Explicit split policy required")
    name = "val.jsonl" if split == "validation" else "test.jsonl"
    keys = ("train.jsonl", "tokenizer.json", name)
    if not isinstance(expected, dict):
        raise ValueError("Missing dataset identity")
    actual = {}
    for key in keys:
        value = expected.get(key)
        if not isinstance(value, str) or not SHA.fullmatch(value):
            raise ValueError("Missing selected split fingerprint: " + key)
        actual[key] = sha_file(Path(data) / key)
        if actual[key] != value:
            raise ValueError("Selected split fingerprint mismatch: " + key)
    return actual

def prompts(phase, suite):
    if phase not in SEEDS or suite not in ("fixed", "studio", "shipped"):
        raise ValueError("Unknown phase/suite")
    if phase == "historical" and suite != "fixed":
        raise ValueError("Historical seeds only apply to fixed protocol")
    rows = []
    for i, seed in enumerate(SEEDS[phase]):
        if suite == "fixed":
            settings = dict(bpm=120, min_events=16, max_events=64, profile=None, tonic=None, mode=None)
        elif suite == "studio":
            # 120-entry repeating stratification: equal six guides, all 12 keys
            # for guided prompts; tempo, mode, length vary deterministically.
            guide = GUIDES[i % 6]
            block = i // 6
            settings = dict(bpm=(72,120,168)[(block+i%6)%3], min_events=16,
                max_events=(24,48,72,96)[(block+i%6)%4], profile=guide,
                tonic=KEYS[(block*7+i%6)%12] if guide else None,
                mode=("major","natural-minor")[(block+i%6)%2] if guide else None)
        else:
            settings = STUDIO_DEFAULT.copy()
        rows.append(dict(id=f"{suite}:{seed}", seed=seed, task="free-generation", settings=settings))
    return rows

def protocol():
    return dict(schema=SCHEMA, seeds={k:[v.start,v.stop-1] for k,v in SEEDS.items()},
        samplers=CONTROLS, shipped=STUDIO_DEFAULT,
        suites={k:digest(prompts("confirmation", k)) for k in ("fixed","studio","shipped")},
        degeneracy="existing-expanded-v1: too short/all rests/single pitch/dominant event 90%/short motif/local run >=8/local motif >=4",
        primary="union of invalid, timeout, degeneracy, forced length ending, or other unmeasured attempt on free-generation",
        bootstrap=dict(replicates=BOOTSTRAP_REPLICATES,seed=BOOTSTRAP_SEED,method="paired independent seed prompts percentile 95%"),
        decision=dict(fixed_upper_delta_strictly_below=0.0, shipped_upper_delta_max=.02,
          target_raw_degenerate=.05,target_forced=.05,target_in_scale=.95,
          target_duration_median_error=.05,target_blind_preference=.65,
          mandatory=["rights","artifact-integrity","editing-locks","roundtrip","no-confirmed-exact-copy",
                     "near-match-review","independent-benefit-over-B","resource-budget","actual-release-export"]))
def protocol_sha():
    return digest(protocol())

def clean_source_commit(root):
    """Require exact tracked source closure before actual model evaluation."""
    status=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=root,text=True)
    if status.strip():
        raise ValueError("Tracked source is modified; freeze exact source before execution")
    value=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip()
    if not re.fullmatch(r"[a-f0-9]{40}",value):
        raise ValueError("Source commit unavailable")
    return value

def verify_confirmation_seal(seal, checkpoint_sha, split_sha, *, arm_id, source_commit, sampler=None):
    """Evidence of the caller's prior selection. Not a signature or clock proof."""
    if not isinstance(seal, dict) or set(seal)!= {"schema","protocol_sha256","test_sha256","arms","selection_rule","source_commit","samplers"}:
        raise ValueError("Invalid selection seal")
    if (seal["schema"]!="rtttl-confirmation-selection-v1" or seal["protocol_sha256"]!=protocol_sha()
        or seal["test_sha256"]!=split_sha or seal["source_commit"]!=source_commit or seal["selection_rule"]!="validation-only-frozen-before-final"):
        raise ValueError("Selection seal does not bind confirmation inputs")
    if not isinstance(source_commit,str) or not re.fullmatch(r"[a-f0-9]{40}",source_commit):
        raise ValueError("Exact source commit required")
    if not isinstance(seal["arms"],dict):
        raise ValueError("Invalid sealed arms")
    samplers=seal["samplers"]
    if not isinstance(samplers,dict) or set(samplers)!=set(seal["arms"]) or any(not isinstance(v,list) or not v or not set(v)<=set(CONTROLS) for v in samplers.values()):
        raise ValueError("Invalid sealed sampler roster")
    if sampler is not None and sampler not in samplers.get(arm_id,[]):
        raise ValueError("Sampler not admitted by confirmation seal")
    arms=seal["arms"]
    if not isinstance(arms,dict) or arm_id not in arms or arms[arm_id]!=checkpoint_sha:
        raise ValueError("Checkpoint not admitted by confirmation seal")
    if not all(isinstance(v,str) and SHA.fullmatch(v) for v in arms.values()):
        raise ValueError("Invalid sealed arm identity")
    return digest(seal)

def failure(row):
    required = ("valid", "timed_out", "degenerate", "forced_eos")
    if any(type(row.get(k)) is not bool for k in required):
        return True
    return row.get("status")!="measured" or not row["valid"] or row["timed_out"] or row["degenerate"] or row["forced_eos"]

def summarize(rows, expected):
    ids=[p["id"] for p in expected]
    by_id = {}
    for row in rows:
        if row.get("id") not in ids or row["id"] in by_id:
            raise ValueError("Unknown or duplicate attempt identity")
        by_id[row["id"]]=row
    # An absent attempt is missing evidence, not an observed model failure.
    complete=len(by_id)==len(ids)
    measured=[r for r in rows if r.get("status")=="measured"]
    result=dict(expected=len(ids),attempted=len(rows),measured=len(measured),complete=complete,
        failed_observed_attempts=sum(failure(r) for r in rows),
        primary_failure_rate=sum(failure(r) for r in rows)/len(ids) if complete and ids else None,
        components={k:sum(r.get(k) is v for r in rows) for k,v in
            (("valid",False),("timed_out",True),("degenerate",True),("forced_eos",True))},
        exact_training_copies=sum(r.get("exact_training_match") is True for r in measured),
        novelty_checked=sum(type(r.get("exact_training_match")) is bool for r in measured))
    return result

def paired_delta(candidate, baseline, expected):
    """All attempts on exact same roster; no opportunistic pairing/denominator."""
    cs,bs=summarize(candidate,expected),summarize(baseline,expected)
    if not cs["complete"] or not bs["complete"]:
        return None
    c={r["id"]:r for r in candidate};b={r["id"]:r for r in baseline}
    d=[int(failure(c[p["id"]]))-int(failure(b[p["id"]])) for p in expected]
    if not d:return None
    # Bootstrap multinomial counts via two binomial draws implemented using
    # random.choices over the paired categorical differences (-1,0,1).
    rng=random.Random(BOOTSTRAP_SEED)
    n=len(d); means=sorted(sum(rng.choices(d,k=n))/n for _ in range(BOOTSTRAP_REPLICATES))
    return dict(paired=n,mean=sum(d)/n,lower95=means[math.floor(.025*(len(means)-1))],
                upper95=means[math.ceil(.975*(len(means)-1))],
                method="paired seed-prompt bootstrap; not across training seeds")
