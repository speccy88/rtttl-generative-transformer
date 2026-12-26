"""Only generic numeric event fixtures; no real recordings or music model."""
import pytest
import torch
from rtttl_gen.rtttl import Song,Event
from rtttl_gen.compound_editor import (BidirectionalEditor,EditorDataset,make_example,observed_example,
    editor_tensors,collate_editor,editor_loss,restore_selected,suggest_pitch_repairs,MASK)
def source(p=67):
    return Song("numeric",132,(Event(60,8),Event(None,32,True),Event(p,4,True),Event(72,16),Event(63,1)))
def test_masked_target_and_interval_information_do_not_leak():
    a,b=source(67),source(68)
    ea=editor_tensors(make_example(a,2,3,corruption="masked"),training=True)
    eb=editor_tensors(make_example(b,2,3,corruption="masked"),training=True)
    for key in ea:
        if key!="target_pitch":assert torch.equal(ea[key],eb[key])
    assert ea["pitch"][2].item()==MASK
    assert ea["target_pitch"][2].item()!=eb["target_pitch"][2].item()
    assert ea["selection"][1].item()==0 # rest locked
    assert "interval" not in ea
def test_real_bidirectional_right_context_and_padding():
    torch.manual_seed(42);model=BidirectionalEditor(context_events=16,d_model=32,n_layers=1,n_heads=4,dropout=0).eval()
    a=source();b=Song(a.name,a.bpm,(*a.events[:3],Event(64,16),a.events[-1]))
    def predictions(song):
        x=collate_editor([editor_tensors(make_example(song,2,3,context_events=16,corruption="masked"))])
        with torch.no_grad():return model(**x)
    assert not torch.equal(predictions(a)[0,2],predictions(b)[0,2])
    short=Song("short",132,a.events[:3])
    aa=editor_tensors(make_example(short,2,3,context_events=16,corruption="masked"))
    bb=editor_tensors(make_example(a,2,3,context_events=16,corruption="masked"))
    with torch.no_grad():
        mixed=model(**collate_editor([aa,bb]));alone=model(**collate_editor([aa]))
    torch.testing.assert_close(mixed[0,:3],alone[0],atol=1e-6,rtol=1e-5)
def test_authored_locks_unchanged_candidate_and_metrics():
    torch.manual_seed(42);m=BidirectionalEditor(context_events=16,d_model=32,n_layers=1,n_heads=4)
    s=source();example=observed_example(s,1,4,observations={2:MASK})
    out=suggest_pitch_repairs(m,example)
    assert set(out)=={2,3}
    assert out[2]["unchanged"]==s.events[2].pitch and s.events[2].pitch in out[2]["alternatives"]
    assert restore_selected(s,1,4,{})==s
    r=restore_selected(s,1,4,{2:70})
    assert r.bpm==s.bpm and r.events[:2]==s.events[:2] and r.events[3:]==s.events[3:]
    assert r.events[2].duration==s.events[2].duration and r.events[2].dotted==s.events[2].dotted
    for changes in ({1:70},{0:70},{4:70},{2:48}):
        with pytest.raises(ValueError):restore_selected(s,1,4,changes)
    with pytest.raises(ValueError):observed_example(s,1,4,observations={1:MASK})
    batch=collate_editor([editor_tensors(make_example(s,1,4,corruption=x),training=True) for x in ("clean","semitone","masked")])
    result=editor_loss(m,batch)
    assert result["targets"]==6 and result["clean_notes"]==2 and result["corrupted_notes"]==2 and result["masked_notes"]==2
    assert result["spans"]==3
    result["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
def test_training_examples_deterministic_by_epoch():
    ds=EditorDataset([source()],context_events=16,seed=19)
    ds.set_epoch(4);a=ds[0];b=ds[0]
    for k in a:assert torch.equal(a[k],b[k])
    assert 1<=int((a["target_pitch"]!=-100).sum())<=16
