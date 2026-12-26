"""Actual cloud Linux direct I/O, synthetic numeric state only."""
import hashlib,io,os
from pathlib import Path
import pytest
import torch
pytest.importorskip("fcntl")
from rtttl_gen import checkpoint_direct as m
from rtttl_gen.compound_training import train_core,_private_run,load_state
from rtttl_gen.compound_model import CompoundTransformer
from rtttl_gen.compound_dataset import CompoundDataset
from rtttl_gen.rtttl import Song,Event
@pytest.fixture
def direct_root(tmp_path):
    if not hasattr(os,"O_DIRECT"):pytest.skip("O_DIRECT unavailable on this host")
    p=tmp_path/"probe"
    try:
        w=m.DirectWriter(p)
        try:w.write(b"numeric");w.finish()
        finally:w.close()
        p.unlink()
    except m.DirectRefusal as e:pytest.skip("Actual filesystem refuses direct I/O: "+str(e))
    return tmp_path
def test_actual_direct_exact_zip_bytes_tail_seek_and_weights_only(direct_root):
    state={"x":torch.arange(1024,dtype=torch.float32),"step":7}
    mem=io.BytesIO();torch.save(state,mem);expected=mem.getvalue()
    p=direct_root/"state.pt"
    sha=m.save_direct_state(p,state,torch.save)
    assert p.stat().st_size==len(expected) and sha==hashlib.sha256(expected).hexdigest()
    with m.DirectReader(p) as f:
        assert m.hash_reader(f)==sha and f.tell()==0
        assert f.read(5)==expected[:5]
        assert f.seek(-3,2)==len(expected)-3 and f.read()==expected[-3:]
        f.seek(0);out=bytearray(11);assert f.readinto(out)==11 and out==expected[:11]
        f.seek(0);got=torch.load(f,map_location="cpu",weights_only=True)
        assert got["step"]==7 and torch.equal(got["x"],state["x"])
        f.verify_unchanged()
    assert p.read_bytes()==expected
def test_direct_multiple_windows_tail_and_limit(direct_root):
    p=direct_root/"multi";payload=b"x"*m.WINDOW+b"tail!"
    w=m.DirectWriter(p)
    try:
        assert w.write(payload)==len(payload) and w.tell()==len(payload)
        w.flush();sha=w.finish()
    finally:w.close()
    assert p.stat().st_size==len(payload) and m.sha256_owned(p)==sha==hashlib.sha256(payload).hexdigest()
    with m.DirectReader(p) as f:
        f.seek(m.WINDOW-2);assert f.read()==b"xxtail!"
        with pytest.raises(m.DirectRefusal):f.seek(-1)
def test_short_write_refuses_and_owned_temp_removed(direct_root,monkeypatch):
    p=direct_root/"failed"
    monkeypatch.setattr(m.os,"pwritev",lambda fd,v,offset:len(v[0])-1)
    with pytest.raises(m.DirectRefusal,match="direct-short-write"):
        m.save_direct_state(p,{},lambda obj,w:w.write(b"numeric"))
    assert not p.exists()
def test_direct_readback_detects_drift_and_rejects_link(direct_root):
    p=direct_root/"state.pt";sha=m.save_direct_state(p,{"x":torch.arange(4)},torch.save)
    # Mutation by this synthetic fixture only, never actual saved state.
    with p.open("r+b") as f:f.seek(0);f.write(b"X");f.flush();os.fsync(f.fileno())
    assert m.sha256_owned(p)!=sha
    link=direct_root/"link";link.symlink_to(p)
    with pytest.raises(m.DirectRefusal):m.sha256_owned(link)
def test_direct_resume_actual_numeric_state_optimizer_exact(direct_root):
    torch.set_num_threads(1)
    songs=[Song("numeric",120,(Event(60,4),Event(64,4))),Song("numeric",121,(Event(61,4),Event(65,4)))]
    train=CompoundDataset(songs,4);val=CompoundDataset(songs[:1],4)
    cfg=dict(seed=42,training=dict(microbatch=1,accumulation=1,epochs=3,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=8,min_delta=.001))
    def build():
        torch.manual_seed(42);return CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=.1)
    a=_private_run(direct_root/"direct-full",create=True);b=_private_run(direct_root/"direct-parts",create=True)
    kwargs=dict(train=train,val=val,config=cfg,identity="a"*64,device=torch.device("cpu"),direct_checkpoint_io=True)
    full=train_core(model=build(),run=a,**kwargs)
    first=train_core(model=build(),run=b,stop_after_steps=2,**kwargs)
    assert first["step"]==2
    rest=train_core(model=build(),run=b,resume=True,**kwargs)
    assert full["step"]==rest["step"]==6 and full["events_seen"]==rest["events_seen"]
    x=load_state(a,"a"*64,direct=True);y=load_state(b,"a"*64,direct=True)
    for k in x["model"]:torch.testing.assert_close(x["model"][k],y["model"][k],rtol=0,atol=0)
    for k,v in x["optimizer"]["state"].items():
        for name,item in v.items():
            if isinstance(item,torch.Tensor):torch.testing.assert_close(item,y["optimizer"]["state"][k][name],rtol=0,atol=0)
    assert x["scheduler"]==y["scheduler"] and len(list(b.glob("state-*.pt")))<=2

def test_alignment_refusal_no_buffered_fallback_and_size_bound(direct_root,monkeypatch):
    p=direct_root/"unsupported"
    def refuse(_):raise m.DirectRefusal("direct-align-unreported")
    with monkeypatch.context() as patch:
        patch.setattr(m,"alignment",refuse)
        with pytest.raises(m.DirectRefusal,match="direct-align-unreported"):m.DirectWriter(p)
    assert not p.exists()
    monkeypatch.setattr(m,"MAX_STATE",3)
    with pytest.raises(m.DirectRefusal,match="direct-write-limit"):
        m.save_direct_state(p,{},lambda obj,w:w.write(b"four"))
    assert not p.exists()
