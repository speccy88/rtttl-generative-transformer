import math
import pytest
import torch
from rtttl_gen.rtttl import Event,Song
from rtttl_gen.matched_likelihood import evaluate_matched,PROTOCOL_SHA256
from rtttl_gen.transformer import TransformerLM
from rtttl_gen.compound_model import CompoundTransformer

def fixtures():
    # Original numeric fixtures; no generated or external musical material.
    return [Song("numeric",120,tuple(Event(pitch=None if i%5==0 else 60+i%7,duration=8,dotted=bool(i%2)) for i in range(n))) for n in (2,127,128)]

def test_uniform_exact_cross_representation():
    v=TransformerLM(vocab_size=940,context_length=256,d_model=16,n_layers=1,n_heads=2,dropout=0)
    c=CompoundTransformer(context_events=128,d_model=16,n_layers=1,n_heads=2,dropout=0)
    for m in (v,c):
        for p in m.parameters():p.data.zero_()
    songs=fixtures();n=257;ends=3
    a=evaluate_matched(v,songs,representation="v1",device="cpu",batch_size=2)
    b=evaluate_matched(c,songs,representation="compound",device="cpu",batch_size=3)
    for r in (a,b):
        assert (r["events"],r["endings"],r["windows"])==(n,ends,4)
        assert r["protocol_sha256"]==PROTOCOL_SHA256
        assert r["generated_output"] is False and r["release_authorized"] is False
    assert a["raw_joint_nll_nats"]==pytest.approx((2*n+ends)*math.log(940),rel=1e-6)
    assert a["legal_joint_nll_nats"]==pytest.approx((n+ends)*math.log(50)+n*math.log(12),rel=1e-6)
    assert b["raw_joint_nll_nats"]==pytest.approx((n+ends)*math.log(2)+n*math.log(49)+n*math.log(12),rel=1e-6)
    assert b["legal_joint_nll_nats"]==b["raw_joint_nll_nats"]
    assert v.training and c.training

def test_real_model_batch_invariance_and_refusal():
    torch.manual_seed(87)
    c=CompoundTransformer(context_events=128,d_model=16,n_layers=1,n_heads=2,dropout=.1)
    songs=fixtures()
    one=evaluate_matched(c,songs,representation="compound",device="cpu",batch_size=1)
    four=evaluate_matched(c,songs,representation="compound",device="cpu",batch_size=4)
    assert one["raw_bits_per_event"]==pytest.approx(four["raw_bits_per_event"],rel=1e-6)
    with pytest.raises(ValueError,match="Insufficient"):
        evaluate_matched(CompoundTransformer(context_events=127,d_model=16,n_layers=1,n_heads=2),songs,representation="compound",device="cpu")
    c.stop_head.bias.data[0]=float("nan")
    with pytest.raises(ValueError,match="Nonfinite"):
        evaluate_matched(c,songs,representation="compound",device="cpu")

def test_pinned_aggregate_missing_mismatched_exposure_and_terminal(tmp_path,monkeypatch):
    import sys,json
    from pathlib import Path
    from rtttl_gen.evaluation_protocol import digest,sha_file
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"scripts"))
    from aggregate_matched import aggregate
    from prepare_athena_jobs import JOBS,SM75_TORCH
    def entry(arm,exposure=1000,bad=False):
        _,_,cfg,params=next(r for r in JOBS if r[0]==arm)
        runtime=dict(torch=SM75_TORCH,cuda="12.6",compute=[7,5],device_name="synthetic fixture")
        raw=100.;legal=80. if arm=="C" else raw
        row=dict(schema="rtttl-matched-validation-receipt-v1",phase="validation",arm=arm,parameters=params,
            config_sha256=digest(json.loads((root/"configs"/cfg).read_text())),run_sha256="a"*64,artifact_sha256="b"*64,
            checksums_sha256="c"*64,validation_sha256="d"*64,train_sha256="e"*64,source_commit="a"*40,training_source_commit="b"*40,
            selected_step=200,selected_events_seen=exposure,training_runtime=runtime,evaluation_runtime={**runtime,"actual_device":"cuda","precision":"fp32"},
            evaluation_seconds=12.,guard_terminal_verified=False,final_test_opened=False,
            metrics=dict(representation="v1" if arm=="C" else "compound",protocol_sha256=PROTOCOL_SHA256,generated_output=False,release_authorized=False,events=10,endings=2,windows=2,
                         raw_joint_nll_nats=raw,legal_joint_nll_nats=legal,raw_bits_per_event=raw/(10*math.log(2)),legal_bits_per_event=legal/(10*math.log(2)),extra_illegal_mass_penalty_bits_per_event=(raw-legal)/(10*math.log(2))))
        p=tmp_path/(arm+".json");p.write_text(json.dumps(row))
        term=tmp_path/(arm+".terminal.json")
        term.write_text(json.dumps(dict(status="verified-owned-matched-validation-terminal",provisional_sha256=sha_file(p),scope_absent=True,cgroup_absent=True,global_swapout_delta=0,exit_status=0,watchdog_breach=bad,invocation_id="f"*32,unit="rtttl-v2-matched-synthetic.service")))
        return dict(receipt=str(p),receipt_sha256=sha_file(p),terminal=str(term),terminal_sha256=sha_file(term))
    entries={"C":entry("C"),"D":entry("D"),"E":entry("E",exposure=1100),"F":entry("F",bad=True)}
    result=aggregate(entries)
    assert not result["complete"] and not result["ranking_authorized"] and not result["release_authorized"]
    assert result["withheld"]=={"F":"withheld-invalid-or-unverified-receipt"}
    assert result["comparisons"]["D"]["descriptive_raw_bits_delta_vs_C"]==0
    assert result["comparisons"]["E"]["descriptive_legal_bits_delta_vs_C"] is None
    entries["D"]["receipt_sha256"]="0"*64
    assert aggregate(entries)["withheld"]["D"]=="withheld-invalid-or-unverified-receipt"
    assert aggregate({})["withheld"]==dict.fromkeys("CDEF","missing")
