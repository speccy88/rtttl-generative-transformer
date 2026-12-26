"""Deterministic ingestion gate for independently reviewed, local song records.

The reviewer must verify composition, edition, transcription and distribution
rights outside the parser. A reviewed manifest hash binds the decision; the
code cannot infer legal clearance. No network, no legacy corpus fallback.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit
from .v2_adapters import adapt, AdapterError, MAX_BYTES
from .rtttl import encode_rtttl, parse_rtttl, song_to_dict
from .tokenizer import EventTokenizer
from .deduplicate import group_families, transition_tokens, split_families, assert_no_leakage, exact_fingerprint

SCHEMA="rtttl-v2-reviewed-inputs-v1"
MAX_MANIFEST=20_000_000
MAX_RECORDS=100_000
MAX_EVENTS=500_000  # bounded initial corpus, not a claim of 50k scalability
MAX_CONTAINMENT_COMPARISONS=2_000_000
PUBLISHED_BEFORE=1931  # conservative year-only cutoff for Dec 2026
SYNTHETIC_FRACTION=0.10
FIELDS={"id","source_id","source_url","source_revision","edition_title","edition_year","edition_locator","composition_evidence","edition_evidence","transcription_evidence","distribution_evidence","authorization_ref","rights_basis","decision","path","sha256","bytes","format","fallback_bpm","family_hint","locked_split","style","confidence","synthetic"}
RIGHTS={"public-domain-historical-edition","original-project-exercise","user-owned-explicit-release"}
FORMATS={"rtttl","abc","musicxml","mxl","midi"}

def digest(raw):return hashlib.sha256(raw).hexdigest()
def canonical(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False)+"\n").encode()
def text(value,limit=512):return isinstance(value,str) and 0<len(value)<=limit and value==value.strip() and not any(ord(c)<32 for c in value)
def sha(value):return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value) is not None
def ident(value):return isinstance(value,str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}",value) is not None
def url(value):
    if not text(value,1024):return False
    try:
        p=urlsplit(value);return p.scheme=="https" and bool(p.hostname) and not p.username and not p.password and not p.query and not p.fragment
    except ValueError:return False

def safe_local(root, rel, expected_bytes=None, limit=MAX_BYTES):
    if not text(rel,200) or "\\" in rel or rel.startswith("/") or any(part in {"",".",".."} for part in rel.split("/")):
        raise ValueError("invalid_local_path")
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError("invalid_input_root")
    directory=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        parts=rel.split("/")
        for component in parts[:-1]:
            nxt=os.open(component,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=directory)
            os.close(directory);directory=nxt
        fd=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
        with os.fdopen(fd,"rb") as f:
            st=os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or not 0<st.st_size<=limit or expected_bytes is not None and st.st_size!=expected_bytes:
                raise ValueError("input_not_regular_or_exact_size")
            raw=f.read(limit+1);end=os.fstat(f.fileno())
            if len(raw)!=st.st_size or (end.st_size,end.st_mtime_ns,end.st_ctime_ns)!=(st.st_size,st.st_mtime_ns,st.st_ctime_ns):raise ValueError("input_changed")
    finally:os.close(directory)
    return raw

def eligibility(r):
    """Stable gate reasons; even approval is conditional on explicit evidence."""
    if not isinstance(r,dict) or set(r)!=FIELDS:return "invalid_manifest_record_schema"
    if r["decision"]!="approved":return "not_reviewed_for_release"
    if r["rights_basis"] not in RIGHTS:return "unsupported_rights_basis"
    if not all(ident(r[k]) for k in ("id","source_id")) or not text(r["source_revision"]) or not sha(r["sha256"]) or type(r["bytes"]) is not int or not 0<r["bytes"]<=MAX_BYTES or r["format"] not in FORMATS:
        return "missing_exact_input_identity"
    if not all(text(r[k]) for k in ("composition_evidence","edition_evidence","transcription_evidence","distribution_evidence","authorization_ref")):
        return "missing_rights_layer"
    if not (r["locked_split"] in (None,"train","validation","test") and (r["family_hint"] is None or ident(r["family_hint"])) and (r["style"] is None or text(r["style"],100)) and (r["fallback_bpm"] is None or type(r["fallback_bpm"]) is int and 25<=r["fallback_bpm"]<=900) and r["confidence"]=="verified" and type(r["synthetic"]) is bool):
        return "ambiguous_metadata_or_extraction"
    if r["rights_basis"]=="public-domain-historical-edition":
        if r["synthetic"] or not url(r["source_url"]) or not text(r["edition_title"]) or not text(r["edition_locator"]) or type(r["edition_year"]) is not int or not 1000<=r["edition_year"]<PUBLISHED_BEFORE:
            return "historical_edition_not_verified_95_years"
    elif r["rights_basis"]=="original-project-exercise":
        if not r["synthetic"] or r["locked_split"] not in (None,"train") or r["edition_year"] is not None:return "synthetic_training_only"
    elif r["synthetic"] or not text(r["authorization_ref"]):return "owner_release_authorization_missing"
    return None

def read_review(path, expected_sha):
    p=Path(path);raw=safe_local(p.parent,p.name,limit=MAX_MANIFEST)
    if not sha(expected_sha) or digest(raw)!=expected_sha:raise ValueError("review_manifest_digest_mismatch")
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError("duplicate_manifest_key")
            out[k]=v
        return out
    m=json.loads(raw,object_pairs_hook=unique)
    if set(m)!={"schema","records","source_disjoint_test_ids","reviewed_at","reviewer"} or m["schema"]!=SCHEMA or not text(m["reviewed_at"]) or not text(m["reviewer"]) or type(m["records"]) is not list or not 0<len(m["records"])<=MAX_RECORDS or type(m["source_disjoint_test_ids"]) is not list or not all(ident(k) for k in m["source_disjoint_test_ids"]):
        raise ValueError("invalid_review_manifest")
    ids=[r.get("id") for r in m["records"] if isinstance(r,dict)]
    if len(ids)!=len(m["records"]) or not all(ident(i) for i in ids) or len(ids)!=len(set(ids)):raise ValueError("duplicate_or_invalid_record_id")
    return m

def families_with_excerpts(songs,rows):
    base,_,report=group_families(songs,max_shingle_postings=4_000_000)
    parent=list(range(len(songs)))
    def find(i):
        while i!=parent[i]:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen={};hints={}
    for i,(family,row) in enumerate(zip(base,rows)):
        if family in seen:union(i,seen[family])
        else:seen[family]=i
        hint=row["family_hint"]
        if hint is not None:
            if hint in hints:union(i,hints[hint])
            else:hints[hint]=i
    # Contiguous excerpt of >=12 transitions, regardless of whole-song length
    # ratio. Anchor after the first START token to avoid absolute pitch.
    # Exact matches are conservative; low-information patterns are already
    # covered by invariant full-sequence matching and are not extra evidence.
    seq=[transition_tokens(s)[1:] for s in songs];index=defaultdict(set);comparisons=edges=0
    for i,original in sorted(enumerate(seq),key=lambda kv:(-len(kv[1]),kv[0])):
        if len(original)<12 or len(set(original))<4:continue
        candidates=index.get(tuple(original[:12]),set())
        for j in sorted(candidates):
            if len(seq[j])<len(original):continue
            comparisons+=1
            if comparisons>MAX_CONTAINMENT_COMPARISONS:raise ValueError("containment_budget_exceeded_not_skipped")
            if any(tuple(seq[j][k:k+len(original)])==tuple(original) for k in range(len(seq[j])-len(original)+1)):
                union(i,j);edges+=1
        for k in range(len(original)-11):index[tuple(original[k:k+12])].add(i)
    buckets=defaultdict(list)
    for i in range(len(songs)):buckets[find(i)].append(i)
    result=[""]*len(songs)
    for members in buckets.values():
        label="family_"+min(base[i].removeprefix("family_") for i in members)
        for i in members:result[i]=label
    return result,{"existing_family_edges":report["approximate_pair_count"],"excerpt_edges":edges,"excerpt_comparisons":comparisons,"limitations":report["limitations"]}

def prepare_release(review_path, review_sha, input_root, output_root, seed=42, fixture_only=False):
    """Input files are opened only after eligibility. Output is private and new."""
    review=read_review(review_path,review_sha)
    out=Path(output_root)
    if out.exists() or out.is_symlink():raise FileExistsError("output_must_be_new")
    accepted=[];songs=[];audit=[];counts=defaultdict(Counter);event_total=0
    tok=EventTokenizer()
    for row in sorted(review["records"],key=lambda r:r["id"]):
        source=row.get("source_id") if ident(row.get("source_id")) else "invalid"
        counts[source]["discovered"]+=1
        entry={"id":row["id"],"source_id":source}
        reason=eligibility(row)
        if reason is None:
            counts[source]["eligible"]+=1
            try:
                raw=safe_local(input_root,row["path"],row["bytes"])
                if digest(raw)!=row["sha256"]:raise ValueError("input_digest_mismatch")
                song,meta=adapt(raw,row["format"],row["fallback_bpm"])
                for recovered in (parse_rtttl(encode_rtttl(song)),tok.decode(tok.encode(song))):
                    if (recovered.bpm,recovered.events)!=(song.bpm,song.events):raise ValueError("roundtrip_failed")
                event_total+=len(song.events)
                if event_total>MAX_EVENTS:raise RuntimeError("release_event_budget_exceeded")
                accepted.append({**row,"normalized_id":exact_fingerprint(song),"metadata":meta});songs.append(song)
                counts[source]["parsed"]+=1;entry["status"]="parsed"
            except (AdapterError,ValueError,OSError) as ex:
                reason=str(ex) if isinstance(ex,(AdapterError,ValueError)) else "local_input_unavailable"
                # Do not emit untrusted raw song text, path or exception details.
                if not re.fullmatch(r"[a-z0-9_-]{1,100}",reason):reason="parser_or_input_rejected"
        if reason:
            counts[source]["rejected"]+=1;entry.update(status="rejected",reason=reason)
        audit.append(entry)
    if not songs:raise ValueError("no_verified_representable_inputs")
    fam,report=families_with_excerpts(songs,accepted)
    by_family=defaultdict(list)
    for i,f in enumerate(fam):by_family[f].append(i)
    assignments={};quarantine={}
    source_holdout=set(review["source_disjoint_test_ids"])
    for f,indices in by_family.items():
        real=[i for i in indices if not accepted[i]["synthetic"]]
        locks={accepted[i]["locked_split"] for i in real if accepted[i]["locked_split"]}
        if any(accepted[i]["source_id"] in source_holdout for i in real):locks.add("test")
        if len(locks)>1:quarantine[f]="conflicting_locked_or_source_disjoint_split";continue
        if real and any(accepted[i]["source_id"] in source_holdout for i in real) and any(accepted[i]["source_id"] not in source_holdout for i in real):
            quarantine[f]="cross_source_holdout_bridge";continue
        if locks:assignments[f]=locks.pop()
    unlocked=[f for f,indices in sorted(by_family.items()) if f not in assignments and f not in quarantine and any(not accepted[i]["synthetic"] for i in indices)]
    # Split independent families, not record count; variant-rich family cannot
    # dominate the split allocation.
    for f,s in zip(unlocked,split_families(unlocked,seed)):assignments[f]=s
    for f,indices in by_family.items():
        if f not in assignments and f not in quarantine:assignments[f]="train"
    keep=[];seen=set();mapping=[];synthetic_candidates=[]
    for i,r in enumerate(accepted):
        f=fam[i];source=r["source_id"];k=r["normalized_id"];split=assignments.get(f)
        entry={"id":r["id"],"source_id":source,"family_id":f,"split":split,"normalized_id":k}
        if f in quarantine:entry.update(status="quarantined",reason=quarantine[f]);counts[source]["quarantined"]+=1
        elif r["synthetic"]:
            if any(not accepted[j]["synthetic"] for j in by_family[f]):entry.update(status="quarantined",reason="synthetic_real_family_overlap");counts[source]["quarantined"]+=1
            else:synthetic_candidates.append((i,entry));entry["status"]="candidate_synthetic"
        elif k in seen:entry["status"]="duplicate";counts[source]["duplicate"]+=1
        else:seen.add(k);keep.append(i);entry["status"]="retained";counts[source]["unique_melodies"]+=1
        mapping.append(entry)
    real_train_events=sum(len(songs[i].events) for i in keep if assignments[fam[i]]=="train")
    budget=int(real_train_events*SYNTHETIC_FRACTION/(1-SYNTHETIC_FRACTION));used=0
    for i,entry in synthetic_candidates:
        source=accepted[i]["source_id"];k=accepted[i]["normalized_id"]
        if k in seen:entry["status"]="duplicate";counts[source]["duplicate"]+=1
        elif used+len(songs[i].events)>budget and not fixture_only:entry.update(status="quarantined",reason="synthetic_cap");counts[source]["quarantined"]+=1
        else:seen.add(k);used+=len(songs[i].events);keep.append(i);entry["status"]="synthetic_retained";counts[source]["synthetic_exercises"]+=1
    split=[assignments[fam[i]] for i in keep];assert_no_leakage([songs[i] for i in keep],split,[fam[i] for i in keep])
    real_fams={fam[i] for i in keep if not accepted[i]["synthetic"]}
    real_splits={assignments[fam[i]] for i in keep if not accepted[i]["synthetic"]}
    if not fixture_only and (len(real_fams)<3 or real_splits!={"train","validation","test"}):
        raise ValueError("insufficient_verified_real_families_or_splits")
    output={"train":[],"val":[],"test":[]}
    for i in keep:
        r=accepted[i];source=r["source_id"];s=assignments[fam[i]];s="val" if s=="validation" else s
        output[s].append({"id":r["id"],"source":source,"family_id":fam[i],"source_sha256":r["sha256"],"song":song_to_dict(songs[i]),"provenance":{k:r[k] for k in ("source_id","source_url","source_revision","edition_title","edition_year","edition_locator","rights_basis","composition_evidence","edition_evidence","transcription_evidence","distribution_evidence","authorization_ref","confidence","synthetic","style","normalized_id","metadata")}})
        counts[source]["events"]+=len(songs[i].events);counts[source][s+"_records"]+=1
    for source in counts:
        for key in ("discovered","eligible","parsed","rejected","duplicate","quarantined","unique_melodies","synthetic_exercises","events","train_records","val_records","test_records"):
            counts[source].setdefault(key,0)
        counts[source]["independent_real_families"]=len({fam[i] for i in keep if accepted[i]["source_id"]==source and not accepted[i]["synthetic"]})
    summary={"schema":"rtttl-v2-release-dataset-v1","review_sha256":review_sha,"seed":seed,"fixture_only":fixture_only,"release_dataset_eligible":not fixture_only,"sources":{s:dict(c) for s,c in sorted(counts.items())},"independent_real_families":len(real_fams),"synthetic_events":used,"real_train_events":real_train_events,"family_report":report,"split_counts":{s:{"records":len(v),"real_melodies":sum(not x["provenance"]["synthetic"] for x in v),"synthetic_exercises":sum(x["provenance"]["synthetic"] for x in v),"events":sum(len(x["song"]["events"]) for x in v),"families":len({x["family_id"] for x in v})} for s,v in output.items()},"leakage_checks_passed":True,"v1_training_overlap":"unknown"}
    out.mkdir(mode=0o700,parents=False)
    def write(name,raw):
        fd=os.open(out/name,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as f:f.write(raw)
    for s,rows in output.items():write(s+".jsonl",b"".join(canonical(r) for r in rows))
    write("tokenizer.json",canonical(tok.to_dict()));write("audit.jsonl",b"".join(canonical(r) for r in audit));write("manifest.jsonl",b"".join(canonical(r) for r in mapping));write("stats.json",canonical(summary))
    write("checksums.json",canonical({p.name:digest(p.read_bytes()) for p in sorted(out.iterdir())}))
    return summary
