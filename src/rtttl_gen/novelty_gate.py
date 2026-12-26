"""Conservative private symbolic novelty audit, NOT a copyright detector.

Only exact identity-reviewed authorized references already present locally.
No external fetch, note reconstruction, rendering or raw-note output. Missing
own-training membership, reference budgets or suspicious observations block
the novelty gate; a low similarity score is never proof of originality.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from .deduplicate import event_key,family_fingerprint,transition_tokens,shingles
from .evaluation_protocol import SHA,digest,sha_file
from .rtttl import Song,song_from_dict

SCHEMA="rtttl-private-novelty-v1"
MAX_REFERENCE_BYTES=256*1024*1024
MAX_REFERENCE_EVENTS=5_000_000
MAX_REFERENCE_ROWS=100_000
MAX_ROW_BYTES=4*1024*1024
MIN_EXCERPT_TRANSITIONS=12
MIN_EXCERPT_FRACTION=.5
NEAR_SCORE=.9

def _regular(path):
    p=Path(path)
    s=p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or p.resolve()!=p.absolute():
        raise ValueError("Exact regular nonlinked artifact required")
    return s

def _json(path,max_bytes=16*1024*1024):
    s=_regular(path)
    if s.st_size>max_bytes:raise ValueError("Metadata size bound")
    return json.loads(Path(path).read_text(encoding="utf8"))

def _checked_ref(data,expected_checksums_sha):
    """Validate approved release dataset identity without opening held-out data."""
    root=Path(data).absolute()
    if not isinstance(expected_checksums_sha,str) or not SHA.fullmatch(expected_checksums_sha):
        raise ValueError("Exact independently reviewed checksum receipt pin required")
    path=root/"checksums.json";_regular(path)
    if sha_file(path)!=expected_checksums_sha:raise ValueError("Reference receipt drift")
    manifest=_json(path)
    required={"train.jsonl","val.jsonl","test.jsonl","tokenizer.json","manifest.jsonl","audit.jsonl","stats.json"}
    if not isinstance(manifest,dict) or set(manifest)!=required or any(not isinstance(v,str) or not SHA.fullmatch(v) for v in manifest.values()):
        raise ValueError("Invalid source corpus checksum roster")
    stats_path=root/"stats.json";_regular(stats_path)
    if sha_file(stats_path)!=manifest["stats.json"]:raise ValueError("Stats identity drift")
    stats=_json(stats_path)
    if stats.get("schema")!="rtttl-v2-release-dataset-v1" or stats.get("fixture_only") is not False or stats.get("release_dataset_eligible") is not True or stats.get("leakage_checks_passed") is not True:
        raise ValueError("Reference release eligibility unavailable; pilot/legacy not a verified release reference")
    if not isinstance(stats.get("review_sha256"),str) or not SHA.fullmatch(stats["review_sha256"]):raise ValueError("Reference review digest invalid")
    counts=stats.get("split_counts",{}).get("train",{})
    rows,events=counts.get("records"),counts.get("events")
    if type(rows) is not int or not 1<=rows<=MAX_REFERENCE_ROWS or type(events) is not int or not rows<=events<=MAX_REFERENCE_EVENTS:
        raise ValueError("Reference exceeds bounded exhaustive audit; not a measured zero")
    t=root/"train.jsonl";s=_regular(t)
    if s.st_size>MAX_REFERENCE_BYTES or sha_file(t)!=manifest["train.jsonl"]:
        raise ValueError("Reference train file drift or bound")
    return t,dict(schema="rtttl-novelty-reference-v1",checksums_sha256=expected_checksums_sha,
        train_sha256=manifest["train.jsonl"],stats_sha256=manifest["stats.json"],
        review_sha256=stats.get("review_sha256"),rows=rows,events=events,scope="common-reference",
        own_model_artifact_sha256=None,own_run_receipt_sha256=None)

def common_reference(data,expected_checksums_sha):
    return _checked_ref(data,expected_checksums_sha)

def bind_owned_best_checkpoint(reference,run,expected_run_receipt_sha,artifact_sha):
    """Bind exact own best training-state artifact, not arbitrary export.
    Trained inference/ONNX export equivalence needs separately reviewed proof.
    """
    if reference.get("scope")!="common-reference" or not isinstance(artifact_sha,str) or not SHA.fullmatch(artifact_sha) or not isinstance(expected_run_receipt_sha,str) or not SHA.fullmatch(expected_run_receipt_sha):
        raise ValueError("Unverified own reference identity")
    run=Path(run).absolute();receipt_path=run/"run.json";s=_regular(receipt_path)
    if s.st_uid!=os.getuid() or s.st_mode&0o077 or sha_file(receipt_path)!=expected_run_receipt_sha:
        raise ValueError("Owned run receipt identity drift")
    receipt=_json(receipt_path)
    if receipt.get("schema") not in ("rtttl-compound-run-v1","rtttl-v1-release-run-v1"):
        raise ValueError("Unknown own training run schema")
    corpus=receipt.get("corpus",{})
    if corpus.get("checksums_sha256")!=reference["checksums_sha256"] or corpus.get("verified",{}).get("train.jsonl")!=reference["train_sha256"]:
        raise ValueError("Artifact own training membership does not match reference")
    index_path=run/"state-index.json";s=_regular(index_path)
    if s.st_uid!=os.getuid() or s.st_mode&0o077:raise ValueError("Owned state index required")
    index=_json(index_path);best=index.get("best")
    if not isinstance(best,dict) or set(best)!={"schema","identity","step","sha256","file"}:
        raise ValueError("No verified selected best owned state")
    if (best["schema"]!="rtttl-compound-training-v1" or best["identity"]!=digest(receipt) or best["sha256"]!=artifact_sha
        or type(best["step"]) is not int or best["step"]<1 or best["file"]!="state-%09d-%s.pt"%(best["step"],artifact_sha)):
        raise ValueError("Best state identity mismatch")
    state=run/best["file"];held=_regular(state)
    if held.st_uid!=os.getuid() or held.st_mode&0o077 or sha_file(state)!=artifact_sha:
        raise ValueError("Exact owned checkpoint bytes missing")
    return {**reference,"scope":"own-training","own_model_artifact_sha256":artifact_sha,
        "own_run_receipt_sha256":expected_run_receipt_sha}

class SuffixAutomaton:
    """Exact longest contiguous token overlap, linear scan per reference."""
    def __init__(self,seq):
        self.next=[{}];self.link=[-1];self.length=[0];last=0
        for token in seq:
            q=len(self.next);self.next.append({});self.length.append(self.length[last]+1);self.link.append(0)
            p=last
            while p>=0 and token not in self.next[p]:
                self.next[p][token]=q;p=self.link[p]
            if p>=0:
                target=self.next[p][token]
                if self.length[p]+1==self.length[target]:self.link[q]=target
                else:
                    clone=len(self.next);self.next.append(self.next[target].copy());self.length.append(self.length[p]+1);self.link.append(self.link[target])
                    while p>=0 and self.next[p].get(token)==target:
                        self.next[p][token]=clone;p=self.link[p]
                    self.link[target]=self.link[q]=clone
            last=q
    def longest(self,seq):
        state=length=best=0
        for token in seq:
            while state and token not in self.next[state]:
                state=self.link[state];length=min(length,self.length[state])
            if token in self.next[state]:
                state=self.next[state][token];length+=1;best=max(best,length)
            else:state=length=0
        return best

def _features(tokens):
    return (shingles(tokens,3),shingles(tuple(x[0] for x in tokens),3),
            shingles(tuple(x[1:] for x in tokens),3))
def _overlap(a,b):
    return sum(w*(len(x&y)/len(x|y) if x or y else 0.) for w,x,y in zip((.55,.30,.15),a,b))

def _new_suffix(song,prefix_events):
    if type(prefix_events) is not int or not 0<=prefix_events<len(song.events):
        raise ValueError("Exact nonempty novel suffix required")
    if len(song.events)>4096:raise ValueError("Candidate event count exceeds audit bound")
    # Recompute transition first-state from new material alone; supplied
    # prefix is never counted toward matches. No raw notes leave this helper.
    return Song("private",song.bpm,tuple(song.events[prefix_events:]))

def screen_symbolic(candidate,references,*,reference,prefix_events=0):
    """Scan every reference, all metrics descriptive and provenance-bound.
    'references' is a private iterator, never a network retrieval source.
    Matching token runs use existing exact transition signatures, omit first
    transition (START) to expose transposed/rhythm-scaled excerpts. This
    measures the defined transition token overlap, not recognition or legal
    originality and does not recover a missing melody.
    """
    song=_new_suffix(candidate,prefix_events)
    tokens=transition_tokens(song)[1:]
    automaton=SuffixAutomaton(tokens);qf=_features(tokens)
    exact=event_key(song);invariant=family_fingerprint(song)
    rows=events=longest=0;max_score=0.;same=family=False
    for r in references:
        rows+=1;events+=len(r.events)
        if rows>MAX_REFERENCE_ROWS or events>MAX_REFERENCE_EVENTS:
            raise ValueError("Reference budget exhausted; no partial novelty result")
        if not r.events:raise ValueError("Malformed reference song")
        same|=event_key(r)==exact
        family|=family_fingerprint(r)==invariant
        rt=transition_tokens(r)[1:]
        longest=max(longest,automaton.longest(rt))
        max_score=max(max_score,_overlap(qf,_features(rt)))
    if not rows or rows!=reference.get("rows") or events!=reference.get("events"):
        raise ValueError("Reference roster incomplete or identity mismatch")
    fraction=longest/max(1,len(tokens))
    suspicious=family or same or max_score>=NEAR_SCORE or longest>=MIN_EXCERPT_TRANSITIONS and fraction>=MIN_EXCERPT_FRACTION
    return dict(schema=SCHEMA,reference_sha256=digest(reference),reference_scope=reference["scope"],
        own_model_artifact_sha256=reference.get("own_model_artifact_sha256"),reference_rows=rows,reference_events=events,
        candidate_event_sha256=digest([song.bpm,exact]),novel_events=len(song.events),excluded_prefix_events=prefix_events,
        exact_event_match=same,transposition_or_uniform_rhythm_match=family,max_weighted_transition_jaccard=max_score,
        longest_contiguous_transition_overlap=longest,overlap_fraction_of_novel_transitions=fraction,
        suspicious_near_match=suspicious,complete=True,metric="joint interval/rest and exact adjacent duration ratios; first transition omitted")

def screen_local(candidate,path,reference,*,prefix_events=0):
    """Hash exact file on held descriptor, stream records, no protected-source fetch."""
    path=Path(path).absolute();s=_regular(path)
    if s.st_size>MAX_REFERENCE_BYTES or reference.get("scope") not in ("common-reference","own-training"):
        raise ValueError("Reference unavailable")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    with os.fdopen(fd,"rb") as f:
        held=os.fstat(f.fileno())
        if (s.st_dev,s.st_ino,s.st_size)!=(held.st_dev,held.st_ino,held.st_size):
            raise ValueError("Reference replaced")
        h=hashlib.sha256()
        for part in iter(lambda:f.read(1024*1024),b""):h.update(part)
        if h.hexdigest()!=reference.get("train_sha256"):raise ValueError("Reference SHA mismatch")
        f.seek(0);seen=set()
        def songs():
            while True:
                line=f.readline(MAX_ROW_BYTES+1)
                if not line:break
                if len(line)>MAX_ROW_BYTES:raise ValueError("Reference record size bound")
                r=json.loads(line)
                ident=r.get("id")
                if not isinstance(ident,str) or not ident or ident in seen or not isinstance(r.get("provenance"),dict):
                    raise ValueError("Malformed or duplicate reference record")
                seen.add(ident)
                yield song_from_dict(r["song"])
        result=screen_symbolic(candidate,songs(),reference=reference,prefix_events=prefix_events)
        f.seek(0);post=hashlib.sha256()
        for part in iter(lambda:f.read(1024*1024),b""):post.update(part)
        if post.hexdigest()!=reference.get("train_sha256"):raise ValueError("Reference changed during audit")
        return result

def novelty_gate(attempts,expected_ids,own_reference,artifact_sha):
    """Fail closed on missing, duplicate, mismatched, exact or unresolved near.
    This is one necessary novelty criterion only, never release authority.
    """
    ids=list(expected_ids)
    if not ids or len(set(ids))!=len(ids):raise ValueError("Invalid sealed attempt roster")
    if not isinstance(own_reference,dict) or own_reference.get("scope")!="own-training" or own_reference.get("own_model_artifact_sha256")!=artifact_sha or not isinstance(own_reference.get("own_run_receipt_sha256"),str) or not SHA.fullmatch(own_reference["own_run_receipt_sha256"]):
        return dict(status="blocked",novelty_gate_pass=False,reason="exact-own-training-membership-unavailable",expected=len(ids),release_authorized=False)
    expected=set(ids);seen=set();checked=exact=near=invalid=0
    ref_sha=digest(own_reference)
    for row in attempts:
        i=row.get("id")
        if i not in expected or i in seen:raise ValueError("Unexpected or duplicate novelty observation")
        seen.add(i);proof=row.get("novelty")
        if row.get("valid") is not True or not isinstance(proof,dict) or proof.get("schema")!=SCHEMA or proof.get("complete") is not True or proof.get("reference_sha256")!=ref_sha or proof.get("reference_scope")!="own-training" or proof.get("own_model_artifact_sha256")!=artifact_sha or proof.get("reference_rows")!=own_reference["rows"] or proof.get("reference_events")!=own_reference["events"] or any(type(proof.get(k)) is not bool for k in ("exact_event_match","transposition_or_uniform_rhythm_match","suspicious_near_match")):
            invalid+=1;continue
        length=proof.get("novel_events");overlap=proof.get("longest_contiguous_transition_overlap")
        ratio=proof.get("overlap_fraction_of_novel_transitions");score=proof.get("max_weighted_transition_jaccard")
        if (type(length) is not int or not 1<=length<=4096 or type(overlap) is not int or not 0<=overlap<=length-1
            or type(ratio) not in (int,float) or not math.isfinite(ratio) or ratio!=overlap/max(1,length-1)
            or type(score) not in (int,float) or not math.isfinite(score) or not 0<=score<=1.000000000000001
            or not isinstance(proof.get("candidate_event_sha256"),str) or not SHA.fullmatch(proof["candidate_event_sha256"])):
            invalid+=1;continue
        expected_suspect=(proof["exact_event_match"] or proof["transposition_or_uniform_rhythm_match"] or score>=NEAR_SCORE or overlap>=MIN_EXCERPT_TRANSITIONS and ratio>=MIN_EXCERPT_FRACTION)
        if proof["suspicious_near_match"]!=expected_suspect:
            invalid+=1;continue
        checked+=1
        hit=proof["exact_event_match"]
        suspect=proof["suspicious_near_match"] or proof["transposition_or_uniform_rhythm_match"]
        exact+=hit;near+=suspect and not hit
    passed=len(seen)==len(ids) and checked==len(ids) and not exact and not near
    return dict(status="pass" if passed else "blocked",novelty_gate_pass=passed,expected=len(ids),attempted=len(seen),checked=checked,
        missing=len(ids)-len(seen),invalid_or_unverified=invalid,exact_training_copies=exact,unresolved_near_matches=near,release_authorized=False)
