"""Original numeric event practice fixtures only (no external music or weights)."""
import math
import pytest
import torch
from rtttl_gen.rtttl import Event,Song,encode_rtttl,parse_rtttl
from rtttl_gen.compound_tokenizer import (
    CompoundTokenizer, CompoundSong, Conditions, tokenizer_for_version,
    BOS,PAD,PITCH_REST,INTERVAL_UNKNOWN,INTERVAL_REST,POSITION_UNKNOWN)
from rtttl_gen.compound_dataset import CompoundDataset,collate_compound
from rtttl_gen.compound_model import CompoundTransformer,compound_loss

def sample():
    return Song("numeric",137,(Event(60,16,True),Event(None,32),Event(107,2),Event(64,8,True),Event(60,4)))

def test_exact_roundtrip_rest_interval_dots_and_unknowns():
    t=CompoundTokenizer();s=sample()
    e=t.encode(s)
    assert e.bpm==137 and e.rows[0]==(0,INTERVAL_UNKNOWN,9,POSITION_UNKNOWN)
    assert e.rows[1][0:2]==(PITCH_REST,INTERVAL_REST)
    assert e.rows[2][1]==94
    assert e.rows[3][1]==4
    assert t.decode(e).events==s.events
    assert parse_rtttl(encode_rtttl(t.decode(e))).events==s.events
    assert t.decode(e).bpm==s.bpm
    assert e.conditions==Conditions()
    assert t.normalized_tempo(120)==0
    assert t.normalized_tempo(240)==1
    assert tokenizer_for_version(1).vocab_size==940
    assert tokenizer_for_version(2).to_dict()==CompoundTokenizer.from_dict(t.to_dict()).to_dict()
    with pytest.raises(ValueError):tokenizer_for_version(3)
    with pytest.raises(ValueError):t.decode(CompoundSong(e.bpm,((0,1,0,POSITION_UNKNOWN),)))
    with pytest.raises(ValueError):Conditions(meter_numerator=4)

def test_windows_count_once_and_true_final_stop_and_drop_old_interval():
    s=sample();ds=CompoundDataset([s],context_events=3)
    rows=[ds[i] for i in range(len(ds))]
    assert len(rows)==3
    assert [r["target_stop"].tolist() for r in rows]==[[0,0,-100],[0,0,-100],[0,1]]
    assert rows[1]["events"][1,1].item()==INTERVAL_UNKNOWN
    targets=[int(p) for r in rows for p in r["target_pitch"] if p!=-100]
    assert targets==[r[0] for r in CompoundTokenizer().encode(s).rows]
    b=collate_compound(rows)
    assert tuple(b["events"].shape)==(3,3,4)
    assert b["events"][2,-1].tolist()==list(PAD)
    assert b["target_stop"][2,-1].item()==-100
    assert b["tempo"].shape==(3,1)
    assert int((b["target_stop"]==0).sum())==len(s.events)

def test_input_features_are_consumed_and_conditional_duration_only():
    torch.manual_seed(123)
    model=CompoundTransformer(context_events=10,d_model=32,n_layers=2,n_heads=4,dropout=0).eval()
    b=collate_compound([CompoundDataset([sample()],context_events=10)[0]])
    assert b["events"][0,0].tolist()==list(BOS)
    assert b["events"][0,1,0].item()==b["target_pitch"][0,0].item()
    chosen=torch.where(b["target_pitch"]>=0,b["target_pitch"],0)
    with torch.no_grad():
        x=model(b["events"],b["tempo"],b["conditions"],chosen)
        changed=b["events"].clone();changed[:,3:,0]=8
        y=model(changed,b["tempo"],b["conditions"],chosen)
        torch.testing.assert_close(x["stop_logits"][:,:3],y["stop_logits"][:,:3])
        torch.testing.assert_close(x["pitch_logits"][:,:3],y["pitch_logits"][:,:3])
        torch.testing.assert_close(x["duration_logits"][:,:3],y["duration_logits"][:,:3])
        z=model(b["events"],b["tempo"],b["conditions"],(chosen+1)%49)
        torch.testing.assert_close(x["stop_logits"],z["stop_logits"],rtol=0,atol=0)
        torch.testing.assert_close(x["pitch_logits"],z["pitch_logits"],rtol=0,atol=0)
        assert not torch.equal(x["duration_logits"],z["duration_logits"])
        # Direct shorter prefix and right-padded batch agree.
        short=model(b["events"][:,:3],b["tempo"],b["conditions"],chosen[:,:3])
        torch.testing.assert_close(x["stop_logits"][:,:3],short["stop_logits"])

def test_joint_nll_uniform_and_actual_backward_only_tiny_fixture():
    torch.manual_seed(42)
    model=CompoundTransformer(context_events=8,d_model=32,n_layers=1,n_heads=4,dropout=0)
    s=sample();b=collate_compound([CompoundDataset([s],context_events=8)[0]])
    with torch.no_grad():
        for head in (model.stop_head,model.pitch_head,model.duration_head[-1]):
            head.weight.zero_();head.bias.zero_()
    r=compound_loss(model,b)
    n=len(s.events)
    assert r["events"]==n and r["endings"]==1 and r["loss_denominator"]==n
    assert r["nll"].item()==pytest.approx((n+1)*math.log(2)+n*(math.log(49)+math.log(12)),rel=1e-6)
    assert r["final_stop_nll"].item()==pytest.approx(math.log(2),rel=1e-6)
    before=model.pitch_head.weight.detach().clone()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    r["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    opt.step()
    assert not torch.equal(before,model.pitch_head.weight)
    malformed=dict(b,target_duration=b["target_duration"].clone());malformed["target_duration"][0,0]=-100
    with pytest.raises(ValueError):compound_loss(model,malformed)

def test_dropout_explicit_controls_unchanged_roundtrip():
    s=sample();cond=Conditions(3,1,4,4)
    keep=CompoundDataset([s],conditions=[cond],positions=[[0,None,5,9,10]],control_dropout=0)
    drop=CompoundDataset([s],conditions=[cond],positions=[[0,None,5,9,10]],control_dropout=1)
    assert tuple(keep[0]["conditions"].tolist())==cond.ids()
    assert tuple(drop[0]["conditions"].tolist())==Conditions().ids()
    assert torch.equal(keep[0]["events"],drop[0]["events"])
    assert keep[0]["events"][0].tolist()==list(BOS)
    assert keep[0]["events"][1,3].item()==0
    assert keep[0]["events"][2,3].item()==POSITION_UNKNOWN

def test_compound_sampler_stop_before_pitch_and_prefix():
    from rtttl_gen.compound_sampling import sample_compound
    class Scripted(torch.nn.Module):
        context_events=4
        def __init__(self):super().__init__();self.calls=0
        def forward(self,events,tempo,conditions):
            self.calls+=1
            b,t,_=events.shape
            stop=torch.full((b,t,2),-30.);stop[:,:,0 if self.calls<4 else 1]=30.
            pitch=torch.full((b,t,49),-30.);pitch[:,:,3]=30.
            return dict(stop_logits=stop,pitch_logits=pitch,states=torch.zeros(b,t,4))
        def duration_logits(self,states,selected_pitch):
            assert selected_pitch.item()==3
            d=torch.full((1,1,12),-30.);d[:,:,9]=30.;return d
    t=CompoundTokenizer();p=t.encode(Song("numeric",120,(Event(60,8),)))
    m=Scripted()
    result,diag=sample_compound(m,bpm=120,prefix=p,min_events=2,max_events=6,top_k=1,seed=5)
    assert result.rows[:len(p.rows)]==p.rows
    assert diag["generated_events"]==3 and not diag["forced_eos"]
    assert t.decode(result).events[-1]==Event(63,16,True)
    m=Scripted()
    r,d=sample_compound(m,bpm=120,min_events=2,max_events=2,seed=5,top_k=1)
    assert d["forced_eos"] and d["generated_events"]==2
    with pytest.raises(InterruptedError):sample_compound(m,bpm=120,cancelled=lambda:True)
    with pytest.raises(ValueError):sample_compound(m,bpm=120,strict_key=True)
