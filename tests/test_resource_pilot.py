"""Synthetic numeric tests only; never real release corpus or GPU evidence."""
import json,subprocess,sys
from pathlib import Path
import pytest
import torch
from rtttl_gen.compound_training import verified_corpus,verified_resource_pilot_corpus,train_core,_private_run
from rtttl_gen.compound_dataset import CompoundDataset
from rtttl_gen.compound_model import CompoundTransformer
from rtttl_gen.rtttl import Song,Event,song_to_dict
from rtttl_gen.evaluation_protocol import sha_file
ROOT=Path(__file__).resolve().parents[1]
def fixture_corpus(tmp,n=60,synthetic=False):
    data=tmp/"data";data.mkdir()
    manifest=[];stats_counts={}
    for name,split,count in (("train","train",n),("val","validation",1),("test","test",1)):
        rows=[]
        for i in range(count):
            ident=f"{name}-{i}";is_synth=synthetic and name=="train" and i==0
            rows.append(dict(id=ident,source="numeric-fixture",family_id=ident,source_sha256="a"*64,song=song_to_dict(Song("numeric",120,(Event(60,4),Event(64,4)))),provenance=dict(normalized_id=ident,synthetic=is_synth)))
            manifest.append(dict(id=ident,source_id="numeric-fixture",family_id=ident,split=split,normalized_id=ident,status="synthetic_retained" if is_synth else "retained"))
        if name!="test":(data/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
        stats_counts[name]=dict(records=count,events=count*2,families=count,real_melodies=count-int(synthetic and name=="train"),synthetic_exercises=int(synthetic and name=="train"))
    (data/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))
    for name in ("audit.jsonl","tokenizer.json"):(data/name).write_text("{}")
    stats=dict(schema="rtttl-v2-release-dataset-v1",fixture_only=True,release_dataset_eligible=False,leakage_checks_passed=True,independent_real_families=n+2-int(synthetic),review_sha256="b"*64,split_counts=stats_counts)
    (data/"stats.json").write_text(json.dumps(stats))
    sums={p.name:sha_file(p) for p in data.iterdir()};sums["test.jsonl"]="f"*64
    (data/"checksums.json").write_text(json.dumps(sums));return data,sha_file(data/"checksums.json")
def test_nonqualifying_real_family_gate_no_test_file(tmp_path):
    data,pin=fixture_corpus(tmp_path)
    train,val,proof=verified_resource_pilot_corpus(data,pin)
    assert len(train)==60 and len(val)==1 and proof["resource_only"] and not proof["release_dataset_eligible"]
    assert not (data/"test.jsonl").exists()
    with pytest.raises(ValueError):verified_corpus(data,pin,100)
@pytest.mark.parametrize("n,synth",[(59,False),(61,True)])
def test_pilot_refuses_too_few_or_synthetic(tmp_path,n,synth):
    d,p=fixture_corpus(tmp_path,n,synth)
    with pytest.raises(ValueError):verified_resource_pilot_corpus(d,p)
def test_numeric_resource_updates_no_model_artifact(tmp_path):
    torch.set_num_threads(1)
    train=CompoundDataset([Song("numeric",120,(Event(60,4),Event(64,4)))],4)
    model=CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=0)
    config=dict(seed=42,training=dict(microbatch=1,accumulation=1,epochs=2,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=8,min_delta=.001))
    run=_private_run(tmp_path/"numeric",create=True)
    kwargs=dict(model=model,train=train,val=None,config=config,run=run,identity="a"*64,device=torch.device("cpu"),stop_after_steps=200,resource_only=True)
    result=train_core(**kwargs)
    assert result["status"]=="resource-pilot-complete" and result["step"]==result["planned"]==200 and result["standard_planned"]==2
    assert not result["release_eligible"] and not result["weights_retained"] and not result["quality_evaluated"]
    assert set(p.name for p in run.iterdir())=={"updates.jsonl"}
    assert len((run/"updates.jsonl").read_text().splitlines())==200
    partial=_private_run(tmp_path/"partial",create=True)
    result=train_core(**dict(kwargs,run=partial,stop_requested=lambda:True))
    assert result["step"]==0 and result["status"]=="resource-pilot-partial" and not list(partial.iterdir())
    with pytest.raises(ValueError):train_core(**dict(kwargs,resume=True))
def test_resource_plan_uses_exact_standard_config_without_authority():
    for arm in ("C","D"):
        r=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/train_resource_pilot.py"),"--arm",arm,"--plan"],capture_output=True,text=True,check=True)
        p=json.loads(r.stdout)
        assert p["minimum_real_training_families"]==60 and p["standard_release_minimum_real_training_families"]==100 and p["update_limit"]==200
        assert not p["actual_dispatch"] and not p["release_eligible"] and not p["weights_retained"]
