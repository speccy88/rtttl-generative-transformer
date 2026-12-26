"""Original numeric fixtures only. No protected or downloaded music."""
import hashlib
import json
import random
from pathlib import Path
import pytest
from rtttl_gen.rtttl import Song,Event,song_to_dict
from rtttl_gen.deduplicate import transition_tokens
from rtttl_gen.novelty_gate import (SuffixAutomaton,screen_symbolic,screen_local,novelty_gate,
    common_reference,bind_owned_best_checkpoint)
from rtttl_gen.evaluation_protocol import sha_file,digest

def song(pitches,duration=16,bpm=120):
    return Song("numeric",bpm,tuple(Event(p,duration) for p in pitches))
def ref(rows,scope="common-reference",artifact=None):
    return dict(schema="rtttl-novelty-reference-v1",scope=scope,rows=len(rows),events=sum(len(r.events) for r in rows),
                train_sha256="a"*64,checksums_sha256="b"*64,own_model_artifact_sha256=artifact,
                own_run_receipt_sha256="c"*64 if scope=="own-training" else None)
def test_automaton_exact_matches_brute_force():
    rng=random.Random(42)
    for _ in range(80):
        a=[rng.randrange(5) for _ in range(rng.randrange(1,30))]
        b=[rng.randrange(5) for _ in range(rng.randrange(1,30))]
        expected=0
        for i in range(len(a)):
            for j in range(len(b)):
                n=0
                while i+n<len(a) and j+n<len(b) and a[i+n]==b[j+n]:n+=1
                expected=max(expected,n)
        assert SuffixAutomaton(a).longest(b)==expected
def test_exact_invariant_and_long_excerpt_overlap_without_raw_output():
    notes=[60,64,61,69,66,62,71,63,65,72,68,70,73,67,74,75]
    a=song(notes);refs=[a];r=ref(refs)
    exact=screen_symbolic(a,refs,reference=r)
    assert exact["exact_event_match"] and exact["suspicious_near_match"]
    translated=song([p+12 for p in notes],duration=8,bpm=90)
    inv=screen_symbolic(translated,refs,reference=r)
    assert not inv["exact_event_match"] and inv["transposition_or_uniform_rhythm_match"]
    assert inv["longest_contiguous_transition_overlap"]==len(notes)-1
    # Prefix/suffix in reference differs, exact contiguous transition overlap
    # remains visible after global transposition.
    excerpt=song([p+12 for p in notes[1:15]],duration=8)
    sub=screen_symbolic(excerpt,refs,reference=r)
    assert sub["longest_contiguous_transition_overlap"]==len(excerpt.events)-1
    assert sub["suspicious_near_match"] and not sub["exact_event_match"]
    assert "numeric" not in json.dumps(sub) and "events" not in sub
def test_prefix_is_entirely_excluded_and_missing_reference_fails():
    a=song([60,64,61,69,66,62,71,63,65,72,68,70,73,67,74,75])
    continuation=Song("private",120,a.events+song([91,99,95,98,102,90,106,92]).events)
    row=screen_symbolic(continuation,[a],reference=ref([a]),prefix_events=len(a.events))
    assert row["novel_events"]==8 and row["excluded_prefix_events"]==16
    assert not row["exact_event_match"] and row["longest_contiguous_transition_overlap"]<8
    with pytest.raises(ValueError):screen_symbolic(continuation,[],reference=ref([a]),prefix_events=16)
    with pytest.raises(ValueError):screen_symbolic(continuation,[a],reference=ref([a]),prefix_events=len(continuation.events))
def test_release_gate_requires_exact_own_scope_complete_roster_and_consistency():
    a=song([60,64,61,69,66,62,71,63,65,72,68,70,73,67,74,75]);b=song([91,99,95,98,102,90,106,92])
    artifact="d"*64;own=ref([a],"own-training",artifact);common=ref([a])
    good=screen_symbolic(b,[a],reference=own)
    assert not good["suspicious_near_match"]
    rows=[dict(id="one",valid=True,novelty=good)]
    assert not novelty_gate(rows,["one"],common,artifact)["novelty_gate_pass"]
    assert novelty_gate(rows,["one"],own,artifact)["novelty_gate_pass"]
    assert not novelty_gate(rows,["one","two"],own,artifact)["novelty_gate_pass"]
    with pytest.raises(ValueError):novelty_gate(rows+rows,["one"],own,artifact)
    exact=screen_symbolic(a,[a],reference=own)
    bad=novelty_gate([dict(id="one",valid=True,novelty=exact)],["one"],own,artifact)
    assert bad["exact_training_copies"]==1 and not bad["novelty_gate_pass"]
    forged=dict(exact,suspicious_near_match=False)
    assert novelty_gate([dict(id="one",valid=True,novelty=forged)],["one"],own,artifact)["invalid_or_unverified"]==1
    assert novelty_gate(rows,["one"],own,artifact)["release_authorized"] is False
def test_streamed_exact_reference_and_artifact_binding_without_heldout(tmp_path):
    a=song([60,64,61,69,66,62,71,63,65,72,68,70,73,67,74,75])
    data=tmp_path/"reference";data.mkdir()
    r={"id":"a","song":song_to_dict(a),"provenance":{"synthetic":True}}
    (data/"train.jsonl").write_text(json.dumps(r)+"\n")
    stats=dict(schema="rtttl-v2-release-dataset-v1",fixture_only=False,release_dataset_eligible=True,leakage_checks_passed=True,
        review_sha256="1"*64,split_counts={"train":{"records":1,"events":len(a.events)}})
    (data/"stats.json").write_text(json.dumps(stats))
    # Synthetic validator fixture receipt, not an actual eligible corpus.
    checks={x:"f"*64 for x in ("val.jsonl","test.jsonl","tokenizer.json","manifest.jsonl","audit.jsonl")}
    checks.update({"train.jsonl":sha_file(data/"train.jsonl"),"stats.json":sha_file(data/"stats.json")})
    (data/"checksums.json").write_text(json.dumps(checks))
    path,common=common_reference(data,sha_file(data/"checksums.json"))
    assert not (data/"test.jsonl").exists()
    result=screen_local(a,path,common)
    assert result["reference_scope"]=="common-reference" and result["exact_event_match"]
    run=tmp_path/"run";run.mkdir(mode=0o700)
    receipt=dict(schema="rtttl-compound-run-v1",corpus=dict(checksums_sha256=common["checksums_sha256"],verified={"train.jsonl":common["train_sha256"]}))
    (run/"run.json").write_text(json.dumps(receipt));(run/"run.json").chmod(0o600)
    payload=b"numeric test artifact, not torch weights";artifact=hashlib.sha256(payload).hexdigest()
    name="state-%09d-%s.pt"%(1,artifact)
    (run/name).write_bytes(payload);(run/name).chmod(0o600)
    pointer=dict(schema="rtttl-compound-training-v1",identity=digest(receipt),step=1,sha256=artifact,file=name)
    (run/"state-index.json").write_text(json.dumps({"latest":pointer,"best":pointer}));(run/"state-index.json").chmod(0o600)
    owned=bind_owned_best_checkpoint(common,run,sha_file(run/"run.json"),artifact)
    assert owned["scope"]=="own-training" and owned["own_model_artifact_sha256"]==artifact
    with pytest.raises(ValueError):bind_owned_best_checkpoint(common,run,sha_file(run/"run.json"),"1"*64)
    (data/"train.jsonl").write_text("drift")
    with pytest.raises(ValueError):screen_local(a,path,common)
