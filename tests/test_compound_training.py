import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import torch
from rtttl_gen.compound_training import (
    verified_corpus,bucket_order,train_core,load_state,_private_run,_atomic_json,run_lock)
from rtttl_gen.compound_dataset import CompoundDataset
from rtttl_gen.compound_model import CompoundTransformer
from rtttl_gen.compound_tokenizer import Conditions,CompoundTokenizer
from rtttl_gen.rtttl import Song,Event,song_to_dict
from rtttl_gen.evaluation_protocol import sha_file
ROOT=Path(__file__).resolve().parents[1]

def original_numeric(i=0):
    return Song("fixture",127+i,(Event(60+i,32),Event(None,16,True),Event(71+i,4),Event(65+i,8)))
def config():
    return {"seed":42,"training":dict(microbatch=1,accumulation=2,epochs=2,precision="fp32",
        learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,
        patience=8,min_delta=.001)}
def build():
    torch.manual_seed(42)
    return CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=.1)
def test_resume_identical_weights_optimizer_schedule_and_coverage(tmp_path):
    torch.set_num_threads(1)
    train=CompoundDataset([original_numeric(i) for i in range(3)],4,augment_semitones=2,control_dropout=.2)
    val=CompoundDataset([original_numeric(4)],4)
    cfg=config();dev=torch.device("cpu");identity="a"*64
    full=_private_run(tmp_path/"full",create=True);part=_private_run(tmp_path/"part",create=True)
    model=build()
    with run_lock(full):
        a=train_core(model=model,train=train,val=val,config=cfg,run=full,identity=identity,device=dev)
    interrupted=build()
    with run_lock(part):
        b=train_core(model=interrupted,train=train,val=val,config=cfg,run=part,identity=identity,device=dev,stop_after_steps=2)
    assert b["status"]=="pilot-stopped"
    assert b["step"]==2
    with run_lock(part):
        c=train_core(model=build(),train=train,val=val,config=cfg,run=part,identity=identity,device=dev,resume=True)
    assert a["step"]==c["step"]==6 and a["events_seen"]==c["events_seen"]==24
    aa,cc=load_state(full,identity),load_state(part,identity)
    for k in aa["model"]:torch.testing.assert_close(aa["model"][k],cc["model"][k],rtol=0,atol=0)
    assert aa["scheduler"]==cc["scheduler"]
    for k,v in aa["optimizer"]["state"].items():
        for name,item in v.items():
            if isinstance(item,torch.Tensor):torch.testing.assert_close(item,cc["optimizer"]["state"][k][name],rtol=0,atol=0)
    assert len(list(part.glob("state-*.pt")))<=2
    with pytest.raises(ValueError):load_state(part,"b"*64)
    ix=json.loads((part/"state-index.json").read_text())
    with (part/ix["latest"]["file"]).open("ab") as f:f.write(b"tamper")
    with pytest.raises(ValueError,match="digest mismatch"):load_state(part,identity)

def test_augmentation_is_deterministic_tonic_matches_and_order(tmp_path):
    songs=[original_numeric(i) for i in range(3)];cond=[Conditions(0,0) for _ in songs]
    d=CompoundDataset(songs,4,conditions=cond,augment_semitones=2)
    d.set_epoch(1)
    rows=[d[i] for i in range(len(d))];first=rows[0]
    shifted=first["target_pitch"][0].item()
    assert first["conditions"][0].item()==shifted%12
    assert torch.equal(first["events"],d[0]["events"])
    assert sorted(i for b in bucket_order(d,4,42,2) for i in b)==list(range(len(d)))
    assert bucket_order(d,4,42,2)==bucket_order(d,4,42,2)
    assert CompoundTokenizer().encode(songs[0]).rows[0][0]==0

def test_fixture_only_or_cross_split_rejected_and_test_file_never_opened(tmp_path):
    data=tmp_path/"dataset";data.mkdir()
    rows={}
    manifest=[]
    for i,name in enumerate(("train","val")):
        split="train" if name=="train" else "validation"
        r=dict(id=name,source="fixture",family_id=name,source_sha256="a"*64,song=song_to_dict(original_numeric(i)),
               provenance=dict(normalized_id=name,synthetic=False))
        rows[name]=r
        (data/(name+".jsonl")).write_text(json.dumps(r)+"\n")
        manifest.append(dict(id=name,source_id="fixture",family_id=name,split=split,normalized_id=name,status="retained"))
    extra=[]
    for i in range(2):
        ident=f"train-extra-{i}"
        r=dict(id=ident,source="fixture",family_id=ident,source_sha256="a"*64,song=song_to_dict(original_numeric(i)),
               provenance=dict(normalized_id=ident,synthetic=False))
        extra.append(r)
        manifest.append(dict(id=ident,source_id="fixture",family_id=ident,split="train",normalized_id=ident,status="retained"))
    with (data/"train.jsonl").open("a") as f:
        for r in extra:f.write(json.dumps(r)+"\n")
    manifest.append(dict(id="heldout",source_id="fixture",family_id="heldout",split="test",normalized_id="heldout",status="retained"))
    (data/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))
    for n in ("tokenizer.json","audit.jsonl"):(data/n).write_text("{}")
    stats=dict(schema="rtttl-v2-release-dataset-v1",fixture_only=False,release_dataset_eligible=True,leakage_checks_passed=True,
        independent_real_families=5,review_sha256="a"*64,split_counts={n:dict(records=k,events=k*4,families=k,real_melodies=k,synthetic_exercises=0) for n,k in (("train",3),("val",1),("test",1))})
    (data/"stats.json").write_text(json.dumps(stats))
    def seal():
        checksums={x.name:sha_file(x) for x in data.iterdir() if x.name!="checksums.json"}
        checksums["test.jsonl"]="f"*64
        (data/"checksums.json").write_text(json.dumps(checksums))
        return sha_file(data/"checksums.json")
    # Synthetic metadata exercises pure validator; not actual released corpus.
    a,b,proof=verified_corpus(data,seal(),3)
    assert len(a)==3 and len(b)==1 and proof["independent_real_training_families"]==3 and proof["unopened_test_sha256"]=="f"*64
    assert not (data/"test.jsonl").exists()
    with pytest.raises(ValueError):verified_corpus(data,seal(),100)
    stats["fixture_only"]=True;(data/"stats.json").write_text(json.dumps(stats))
    with pytest.raises(ValueError):verified_corpus(data,seal(),3)
    stats["fixture_only"]=False;(data/"stats.json").write_text(json.dumps(stats))
    manifest[-1]["family_id"]="train";(data/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))
    with pytest.raises(ValueError,match="[Cc]ross-split"):verified_corpus(data,seal(),3)

def test_actual_cli_plan_and_cuda_no_fallback(tmp_path):
    cmd=[sys.executable,"-B",str(ROOT/"scripts/train_compound.py"),"--config",str(ROOT/"configs/compound_job_2m.json")]
    r=subprocess.run(cmd+["--plan"],capture_output=True,text=True,check=True)
    assert json.loads(r.stdout)["training_started"] is False
    if not torch.cuda.is_available():
        out=tmp_path/"run"
        r=subprocess.run(cmd+["--execute","--run",str(out),"--data",str(tmp_path/"missing"),"--checksums-sha256","a"*64],capture_output=True,text=True)
        assert r.returncode!=0 and "CUDA unavailable" in r.stderr and not out.exists()
