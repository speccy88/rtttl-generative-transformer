"""Arm C synthetic numeric optimizer/masking and exact no-CUDA CLI refusal."""
import json,math,sys,subprocess
from pathlib import Path
import pytest
import torch
from rtttl_gen.v1_release_training import V1ReleaseDataset,collate_v1_release,v1_release_loss,v1_release_validate,v1_group_counts
from rtttl_gen.compound_training import train_core,run_lock,_private_run,load_state
from rtttl_gen.transformer import TransformerLM
from rtttl_gen.rtttl import Event,Song
ROOT=Path(__file__).resolve().parents[1]
def numeric(i):
    return Song("fixture",130+i,tuple(Event(60+i+j,16) for j in range(5)))
def toy():
    torch.manual_seed(13)
    return TransformerLM(vocab_size=940,context_length=8,d_model=16,n_layers=1,n_heads=2,dropout=.1)
def test_v1_token_loss_denominator_preserves_original_tempo_and_eos():
    s=numeric(0);d=V1ReleaseDataset([s],context_tokens=8)
    rows=[d[i] for i in range(len(d))]
    assert len(rows)==2 and rows[1]['targets'][0].item()==-100
    b=collate_v1_release(rows);model=toy()
    with torch.no_grad():model.token_embedding.weight.zero_()
    r=v1_release_loss(model,b)
    assert r['events']==5 and r['endings']==1 and r['loss_denominator']==12
    assert r['nll'].item()==pytest.approx(12*math.log(940),rel=1e-6)
    assert r['event_nll'].item()==pytest.approx(11*math.log(940),rel=1e-6)
    assert v1_group_counts(d,[[0],[1]])==(5,12)
    assert v1_release_validate(model,d,1,torch.device('cpu'))['bits_per_event']==pytest.approx(11/5*math.log2(940),rel=1e-6)
def test_c_shared_checkpoint_resume_identical_tiny_numeric(tmp_path):
    torch.set_num_threads(1)
    train=V1ReleaseDataset([numeric(i) for i in range(3)],8,2);val=V1ReleaseDataset([numeric(4)],8)
    c={"seed":42,"training":dict(microbatch=1,accumulation=2,epochs=2,precision="fp32",learning_rate=.001,weight_decay=.01,warmup_fraction=.04,min_lr_ratio=.1,gradient_clip=1.,checkpoint_every=1,patience=8,min_delta=.001)}
    dev=torch.device('cpu');id='b'*64
    full=_private_run(tmp_path/'full',True);part=_private_run(tmp_path/'part',True)
    kw=dict(train=train,val=val,config=c,identity=id,device=dev,loss_fn=v1_release_loss,collate_fn=collate_v1_release,validation_fn=v1_release_validate,group_counts_fn=v1_group_counts)
    with run_lock(full):a=train_core(model=toy(),run=full,**kw)
    with run_lock(part):b=train_core(model=toy(),run=part,**kw,stop_after_steps=2)
    with run_lock(part):c=train_core(model=toy(),run=part,**kw,resume=True)
    assert b['step']==2 and a['step']==c['step']==6 and a['events_seen']==c['events_seen']==30
    aa,cc=load_state(full,id),load_state(part,id)
    for k in aa['model']:torch.testing.assert_close(aa['model'][k],cc['model'][k],rtol=0,atol=0)
    assert aa['scheduler']==cc['scheduler']
def test_actual_arm_c_plan_and_cuda_refusal(tmp_path):
    cmd=[sys.executable,'-B',str(ROOT/'scripts/train_v1_release.py'),'--config',str(ROOT/'configs/v1_release_job_2m.json')]
    r=subprocess.run(cmd+['--plan'],capture_output=True,text=True,check=True)
    assert json.loads(r.stdout)['architecture']['vocab_size']==940
    if not torch.cuda.is_available():
        out=tmp_path/'newrun'
        r=subprocess.run(cmd+['--execute','--data',str(tmp_path/'missing'),'--checksums-sha256','a'*64,'--run',str(out)],capture_output=True,text=True)
        assert r.returncode!=0 and 'CUDA unavailable' in r.stderr and not out.exists()
