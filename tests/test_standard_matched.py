"""Source-only numeric fixtures: no real corpus, model artifact or hardware."""
import hashlib,importlib.util,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import pytest
from rtttl_gen.evaluation_protocol import digest
from rtttl_gen.rtttl import Song,Event,song_to_dict
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('standard_matched',ROOT/'scripts/evaluate_standard_matched.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def put(p,v,lines=False):
    b=(''.join(json.dumps(x)+'\n' for x in v) if lines else json.dumps(v)+'\n').encode();p.write_bytes(b);p.chmod(0o600);return hashlib.sha256(b).hexdigest()
def test_isolated_plans_and_closed_disabled_execution():
    cmd=[sys.executable,'-I','-B',str(ROOT/'scripts/evaluate_standard_matched.py')]
    for arm in ('A','C','D'):
        v=json.loads(subprocess.check_output(cmd+['--arm',arm,'--plan'],text=True));assert v['checkpoint_approved'] is (arm=='D') and v['windows'] is None and (v['events'],v['endings'])==(1850,19) and not v['actual_execution']
        r=subprocess.run(cmd+['--arm',arm,'--execute','--run','/private/never','--data','/private/never','--output','/private/never','--terminal','/private/never'],capture_output=True,text=True);assert r.returncode==2 and r.stderr=='' and json.loads(r.stdout)==m.withheld('arguments','validation')
    assert m.failure_category(ImportError('/private/secret'))=='import' and 'secret' not in json.dumps(m.withheld('native-import','import'))
def dataset(tmp,monkeypatch):
    data=tmp/'data';data.mkdir(mode=0o700)
    manifest=[dict(status='retained',id=str(i),family_id=str(i),normalized_id='n'+str(i),source_id='numeric-fixture',split='train' if i<101 else 'validation' if i<120 else 'test') for i in range(143)]
    # Abstract repeated rest only; no melody fixture. Exact 1850 original events.
    counts=[200]+[91]*17+[103];assert sum(counts)==1850
    rows=[dict(id=r['id'],family_id=r['family_id'],source=r['source_id'],source_sha256='a'*64,provenance=dict(normalized_id=r['normalized_id'],synthetic=False),song=song_to_dict(Song('numeric',120,(Event(None,4),)*n))) for r,n in zip(manifest[101:120],counts)]
    stats=dict(schema='rtttl-v2-release-dataset-v1',fixture_only=False,release_dataset_eligible=True,leakage_checks_passed=True,independent_real_families=143,review_sha256='f'*64,split_counts={k:dict(records=n,real_melodies=n,synthetic_exercises=0,families=n,events=e) for k,n,e in [('train',101,8985),('val',19,1850),('test',23,1939)]})
    checks={k:'b'*64 for k in ('train.jsonl','audit.jsonl','tokenizer.json','test.jsonl')};checks['val.jsonl']=put(data/'val.jsonl',rows,True);checks['manifest.jsonl']=put(data/'manifest.jsonl',manifest,True);checks['stats.json']=put(data/'stats.json',stats)
    monkeypatch.setattr(m,'STATS',checks['stats.json']);monkeypatch.setattr(m,'CHECKSUMS',put(data/'checksums.json',checks));return data,checks,stats

def test_exact_val_scope_and_measured_windows(tmp_path,monkeypatch):
    data,checks,stats=dataset(tmp_path,monkeypatch);songs,c,s,w=m.read_val(data);assert c==checks and s==stats and len(songs)==19 and w==20
    for name in ('test.jsonl','train.jsonl','other'):
        p=data/name;p.write_text('must not read');p.chmod(0o600)
        with pytest.raises(ValueError):m.read_val(data)
        p.unlink()
    (data/'val.jsonl').write_text('drift')
    with pytest.raises(ValueError):m.read_val(data)
@pytest.mark.parametrize('arm',('C','D'))
def test_certified_complete_best_only_and_refusals(tmp_path,monkeypatch,arm):
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.compound_tokenizer import CompoundTokenizer
    data,checks,stats=dataset(tmp_path,monkeypatch);run=tmp_path/('standard-'+arm+'-fixture');run.mkdir(mode=0o700);name,cfg_sha,params,schema=m.CONFIGS[arm];cfg=json.loads((ROOT/'configs'/name).read_text());tok=(EventTokenizer() if arm=='C' else CompoundTokenizer()).to_dict();commit,tree=m.SOURCES[arm]
    proof=dict(checksums_sha256=m.CHECKSUMS,verified={k:v for k,v in checks.items() if k!='test.jsonl'},unopened_test_sha256=checks['test.jsonl'],review_sha256=stats['review_sha256'],independent_real_families=143,independent_real_training_families=101)
    r=dict(schema=schema,arm=arm,source_commit=commit,source_tree=tree,standard_config_sha256=cfg_sha,config=cfg,tokenizer=tok,parameters=params,checkpoint_io=m.DIRECT_IO,corpus=proof,training_real_families=101,training_original_events=8985,validation_real_families=19,validation_original_events=1850,release_authorized=False,validation_only=True,test_opened=False,runtime=dict(torch='2.13.0+cu126',cuda='12.6',compute=[7,5]),schedule=dict(updates_per_epoch=1,planned=60,epochs=60));identity=digest(r)
    v=dict(step=60,epoch=60,metrics=dict(events=1850,bits_per_event=2.1));best='c'*64;latest='d'*64
    ix={k:dict(schema='rtttl-compound-training-v1',identity=identity,step=n,sha256=h,file='state-%09d-%s.pt'%(n,h)) for k,n,h in [('best',59,best),('latest',60,latest)]}
    for p in ix.values(): (run/p['file']).touch(mode=0o600)
    (run/'trainer.lock').touch(mode=0o600)
    status=dict(schema='rtttl-standard-direct-training-segment-v1',identity=identity,arm=arm,source_commit=commit,status='complete',planned=60,step=60,completed_epochs=60,stale_validations=1,stop_reason='full-schedule',guard_terminal_verified=False,release_authorized=False,test_opened=False,actual_device='cuda:0',checksums_sha256=m.CHECKSUMS,stats_sha256=m.STATS,validation_latest=v,best_validation_bits_per_event=2.,events_seen=60,best_checkpoint_sha256=best,latest_checkpoint_sha256=latest)
    ledger=dict(run_sha256=put(run/'run.json',r),status_sha256=put(run/'status.json',status),index_sha256=put(run/'state-index.json',ix),updates_sha256=put(run/'updates.jsonl',[dict(step=i+1,epoch=i,events=1,nll=.1,gradient_norm=.1,lr=.1,seconds=.1) for i in range(60)],True),validation_sha256=put(run/'validation-latest.json',v),latest_checkpoint_sha256=latest,best_checkpoint_sha256=best)
    t=dict(status='verified-owned-standard-direct-segment-terminal',arm=arm,source_commit=commit,source_tree=tree,identity=identity,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,exit_status=0,prior_causal_fp16_smoke_sha256=m.CAUSAL,provisional_sha256='e'*64,unit='rtttl-v2-standard-'+arm.lower()+'-fixture.service',invocation_id='a'*32,ledger=ledger,step=60)
    term=tmp_path/'terminal.json';pin=dict(terminal_sha256=put(term,t),best_sha256=best,identity=identity,best_step=59,checkpoint_bytes=24,ledger=ledger);a=SimpleNamespace(arm=arm,run=run,terminal=term,terminal_sha256=pin['terminal_sha256'],artifact_sha256=best)
    assert m.verify_selected(a,pin,checks,stats,cfg)[2]==ix['best']
    monkeypatch.setattr(m,'APPROVED_SELECTION',{arm:pin});assert m.admission(a)==pin
    a.artifact_sha256=latest
    with pytest.raises(ValueError):m.admission(a)
    a.artifact_sha256=best
    # Tampered status even when forged terminal+pin ledger updated must not admit partial.
    for bad in ('cooperative-stop','pilot-stopped'):
        ledger2=dict(ledger,status_sha256=put(run/'status.json',dict(status,status=bad)));pin2=dict(pin,ledger=ledger2,terminal_sha256=put(term,dict(t,ledger=ledger2)))
        with pytest.raises(ValueError):m.verify_selected(a,pin2,checks,stats,cfg)
    put(run/'status.json',status)
    for field,val in [('scope_absent',False),('source_commit','1'*40),('global_swapout_delta',1),('status','verified-owned-exploratory-segment-terminal')]:
        pin2=dict(pin,terminal_sha256=put(term,dict(t,**{field:val})))
        with pytest.raises(ValueError):m.verify_selected(a,pin2,checks,stats,cfg)

def test_direct_numeric_state_exact_size_and_digest(tmp_path):
    import torch
    from rtttl_gen.checkpoint_direct import save_direct_state,DirectRefusal
    path=tmp_path/'numeric.pt';identity='a'*64
    try:sha=save_direct_state(path,dict(identity=identity,step=3,events_seen=7,model={'x':torch.arange(4)}),torch.save)
    except DirectRefusal as exc:pytest.skip('actual direct I/O unsupported: '+str(exc))
    p=dict(step=3,sha256=sha)
    assert torch.equal(m.load_owned_state(path,p,identity,path.stat().st_size)['model']['x'],torch.arange(4))
    for bad,size in [(dict(p,sha256='b'*64),path.stat().st_size),(p,path.stat().st_size+1)]:
        with pytest.raises(ValueError):m.load_owned_state(path,bad,identity,size)


def test_explicit_full_or_patience_completion_only():
    assert m.complete_reason("full-schedule",60,1,8)
    assert m.complete_reason("patience",17,8,8)
    for reason,epoch,stale in (("patience",17,7),("patience",17,9),("patience",60,8),("full-schedule",59,1),("cooperative",60,1),("full-schedule",60,None),("patience",8,8)):
        assert not m.complete_reason(reason,epoch,stale,8)
