"""Authored numeric symbolic fixtures only; no trained model or generated output."""
import json
from pathlib import Path
import subprocess,sys
import pytest
from rtttl_gen.compound_final import identity,evaluate_attempt,summarize_attempts
from rtttl_gen.compound_tokenizer import CompoundTokenizer
from rtttl_gen.rtttl import Song,Event,song_to_dict
from rtttl_gen.novelty_gate import screen_symbolic
from rtttl_gen.evaluation_protocol import prompts,sha_file
ROOT=Path(__file__).resolve().parents[1]
def fixture(pitches):
    return Song("private-numeric-fixture",120,tuple(Event(p,16,bool(i%2)) for i,p in enumerate(pitches)))
def test_exact_novelty_gate_and_scalar_output_no_raw_candidate():
    item=prompts("confirmation","fixed")[0]
    a=fixture([60,64,61,69,66,62,71,63,65,72,68,70,73,67,74,75])
    artifact="a"*64
    own=dict(scope="own-training",own_model_artifact_sha256=artifact,own_run_receipt_sha256="b"*64,rows=1,events=len(a.events))
    def sample(**kw):
        assert kw["comparison_repetition"]["max_motif_repeats"]==3
        return CompoundTokenizer().encode(a),dict(forced_eos=False,generated_events=16,penalty_steps=1,pitch_run_blocks=0,motif_blocks=0)
    args=dict(identity=identity("confirmation","guarded"),arm="D",source_commit="c"*40,artifact_sha256=artifact,selection_seal_sha256="d"*64,sample=sample,screen=lambda song:screen_symbolic(song,[a],reference=own))
    r=evaluate_attempt(item,**args)
    assert r["valid"] and r["status"]=="measured" and r["candidate_withheld"] and not r["rendered"]
    assert r["novelty_status"]=="withheld-suspicious" and r["exact_training_match"]
    assert not summarize_attempts([r],[item],own,artifact)["novelty"]["novelty_gate_pass"]
    raw=json.dumps(r)
    assert "private-numeric-fixture" not in raw and '"rows"' not in raw and '"pitches"' not in raw
    def fail(**kw):raise RuntimeError("private error should not escape")
    r=evaluate_attempt(item,**{**args,"sample":fail})
    assert r["status"]=="infrastructure_failure" and r["valid"] is None and "private error" not in json.dumps(r)
    r=evaluate_attempt(item,**{**args,"screen":lambda x:{"complete":True}})
    assert r["status"]=="measured" and r["novelty_status"]=="reference-unavailable-or-bound-exceeded" and "novelty" not in r
    with pytest.raises(ValueError,match="fixed"):identity("confirmation","guarded","studio")
def test_exact_final_metadata_and_test_rows(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from evaluate_compound import verified_final_test
    a=fixture([60,62,65,63]);row=dict(id="test-one",source="numeric",family_id="f1",source_sha256="a"*64,song=song_to_dict(a),provenance=dict(synthetic=False,normalized_id="n1"))
    manifest=dict(id="test-one",status="retained",split="test",source_id="numeric",family_id="f1",normalized_id="n1")
    (tmp_path/"manifest.jsonl").write_text(json.dumps(manifest)+"\n")
    (tmp_path/"stats.json").write_text(json.dumps(dict(split_counts={"test":dict(records=1,families=1,events=4)})))
    (tmp_path/"test.jsonl").write_text(json.dumps(row)+"\n")
    proof=dict(unopened_test_sha256=sha_file(tmp_path/"test.jsonl"),verified={k:sha_file(tmp_path/k) for k in ("manifest.jsonl","stats.json")})
    assert verified_final_test(tmp_path,proof)==[a]
    row["provenance"]["synthetic"]=True;(tmp_path/"test.jsonl").write_text(json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="hash drift"):verified_final_test(tmp_path,proof)
    proof["unopened_test_sha256"]=sha_file(tmp_path/"test.jsonl")
    with pytest.raises(ValueError,match="identity mismatch"):verified_final_test(tmp_path,proof)
def test_actual_plan_and_confirmation_requires_seal():
    cmd=[sys.executable,"-B",str(ROOT/"scripts/evaluate_compound.py"),"--arm","D","--phase","confirmation","--sampler","guarded"]
    r=subprocess.run(cmd+["--plan"],capture_output=True,text=True,check=True)
    p=json.loads(r.stdout);assert p["attempts"]==1080 and p["selection_seal_required"] and not p["actual_dispatch"]
    r=subprocess.run(cmd+["--execute","--run","/not-read","--data","/not-read","--output","/not-created","--run-sha256","a"*64,"--artifact-sha256","b"*64,"--checksums-sha256","c"*64],capture_output=True,text=True)
    assert r.returncode!=0 and "pre-final independent seal required" in r.stderr

def test_opt_in_shared_motif_filter_scripted_numeric_fixture():
    import torch
    from rtttl_gen.compound_sampling import sample_compound
    class Scripted(torch.nn.Module):
        context_events=8
        def forward(self,events,tempo,conditions):
            b,t,_=events.shape
            stop=torch.full((b,t,2),-30.);stop[:,:,0]=30.
            pitch=torch.full((b,t,49),-30.);pitch[:,:,0]=30.;pitch[:,:,2]=29.
            return dict(stop_logits=stop,pitch_logits=pitch,states=torch.zeros(b,t,4))
        def duration_logits(self,states,selected_pitch):
            z=torch.full((1,1,12),-30.);z[:,:,1]=30.;return z
    prefix=CompoundTokenizer().encode(fixture([60,61,60,61,60,61]))
    c=dict(repetition_penalty=1.,repetition_window=16,max_pitch_run=0,max_motif_repeats=3,max_motif_length=16)
    q,d=sample_compound(Scripted(),bpm=120,prefix=prefix,min_events=1,max_events=1,top_k=1,comparison_repetition=c)
    assert q.rows[:len(prefix.rows)]==prefix.rows and q.rows[-1][0]==2
    assert d["motif_blocks"]==1 and d["forced_eos"]
    with pytest.raises(ValueError,match="separate"):sample_compound(Scripted(),bpm=120,comparison_repetition=c,repetition_penalty=.2)
