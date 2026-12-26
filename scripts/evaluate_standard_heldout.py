#!/usr/bin/env python3
"""Predeclared paired A/D heldout likelihood only; no generation; separately guarded one-shot."""
import argparse,gc,hashlib,json,math,os,random,stat,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE_A_SOURCE=(8441,'ae22c377b0b5c1d84f29068aac5a72587164401bb7d2c61ffbd07dc91b68f2fe')
BASE_NATIVE_A_SOURCE=(9494,'144ad46f3e94d0b7d1282d38f2a41b2ce5070e4242e76ebbbef44eb8568d53c0')
BASE_C_D_SOURCE=(19009,'aa83eda3ce85f0bba9ac52f46989b762ac0fc4be757eb8676ef189dc9f6db510')
CHECKSUMS='73771b0369cf0c34f1740848a51ef519c4462ff417f7a1a398a693e9a57727ff'
STATS='486238680eb3a46772bd397dbb0958faf10c14bb78d0a1bf1204c9fad005908c'
MANIFEST='ffdec0d8ee27c35ab8352bcb67884ef9a4f722ca885c11f4ee06b39883e72880'
VAL='b9793b5b14e291da72d50258a7954b2f841285c797e705c9f8f4fb4d52228cb2'
PROTOCOL='d16cc722c2820bbe50522b819f2ff14773df5f83c0dc7bb985542860be79a653'
FAMILIES=23;EVENTS=1939
D_PIN=dict(terminal_sha256='2d68259841bd20fc6f0d0ac5fa83c6ab14106ab23e4004bcd254b0ed231f2ebd',best_sha256='d02ea76d361636ee58658df43754cf338ca0b4aaf2006a632401daf0eeb52a86',identity='6e82f533d3517a4410b23feaeab4698cd520c7921db26c8ea03ac5fa1ebc97db',best_step=232,checkpoint_bytes=23746939,ledger=dict(run_sha256='a62a575021f8a65126532ce55c9cb844300f4bc6ecea5b1881f4f40619dd265e',status_sha256='ab494315886bce15d419a90c283195cf8015c2d66d6990bf98dbe44d69f8a04c',index_sha256='919c32cfa9ad74adfd99a36170ce123c715f2040fdd7e612fa4da1733a887479',updates_sha256='5ef54bdb45b3b38460d3f6ba2ac3cfdfe3ad7668309c202bff7f642e481fe55a',validation_sha256='9b40aa4e1284bed0b840c86d85af8f756a873d6b1a0ab4675ee9e66bb52476ff',latest_checkpoint_sha256='8df57c4bddd3dcec9fe72754cae445702ba4999f07fe23f8aa7d5c136bf060d6',best_checkpoint_sha256='d02ea76d361636ee58658df43754cf338ca0b4aaf2006a632401daf0eeb52a86'))
D_MATCHED_VALIDATION_TERMINAL='d91b2cec96b96810f47943bc00baf47f8b741880d8b3b52be0654bca71b0b45e'
D_MATCHED_VALIDATION_RESULT='20c10c57c66e3e68307acd65c3bf754e77c2dc6745c84912df9deb2ae7ad3cca'
PREDECLARATION=dict(schema='rtttl-standard-heldout-paired-likelihood-v1',selection='D exact best232 selected on validation before test; A original V1 fixed',primary='D-minus-A raw joint bits per original event; negative favors D',secondary='D-minus-A legal-grammar joint bits per original event',cluster='one independent V2 family, one observed ending per family',bootstrap='paired percentile family-cluster resampling with replacement, event weighted within bootstrap',replicates=10000,bootstrap_seed=20261226,confidence_level=.95,window_policy='nonoverlap127, common supplied BPM, true EOS only; count computed from exact test roster',device='both native SM75 FP32 CUDA, sequential models; no CPU fallback',v1_membership='unknown; not an independent V1 holdout',interpretation='descriptive comparative heldout likelihood, not musical quality/novelty/noninferiority/release')
PREDECLARATION_SHA=hashlib.sha256(json.dumps(PREDECLARATION,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
# Exact independently staged test metadata only; no actual test bytes read here.
TEST_MEMBER_SHA='2964dc6b0be66520e0b9c5269dc5ffb1068820c02b6229e67a6db082caf48c78'
TEST_MEMBER_BYTES=131156
TEST_ARCHIVE_SHA='f61441536e6266daeae0d2414b2787f5d5c6f641d660bae15b8432ea5f73b8e5'
TEST_ARCHIVE_BYTES=25533
NATIVE_A_TERMINAL_SHA='0ebb8b226ba325addc63afac4c6aa5a25883a55ce024be3762fc268177b23dac'
NATIVE_A_RESULT_SHA='82fee3072bc9663e99416f5b178d5dc0f3aa0ccd486f2812cafdebfc46b940e5'
NATIVE_A_TERMINAL=Path('/home/fred/experiments/rtttl-v2-standard-matched-a-20261226t1425z/outer/rtttl-v2-standard-matched-a-20261226t1425z/matched-validation-terminal.json')
NATIVE_A_RESULT=NATIVE_A_TERMINAL.parent/'result/matched-validation.json'
NATIVE_A_SOURCE='7cc678c4aedbe4efb2671570696745e119b10ebd'
NATIVE_A_TREE='9ce204ca6d7db96eb85e189c4fcf565ad03a6011'
NATIVE_A_INVOCATION='2a8c4fd9ca3244078891bbf15a05aad2'
D_MATCHED_TERMINAL=Path('/home/fred/experiments/rtttl-v2-standard-matched-d-20261226t1148z/outer/rtttl-v2-standard-matched-d-20261226t1148z/matched-validation-terminal.json')
D_MATCHED_RESULT=D_MATCHED_TERMINAL.parent/'result/matched-validation.json'
D_MATCHED_SOURCE='2070bda4e2aac0183f03f8e31ff949604fc81b1c'
D_MATCHED_TREE='734a31611d0a93b7a39425ac658743527016ede4'
# Exact reviewed one-shot pin; outer physical dispatch remains separate.
APPROVED_HOLDOUT=dict(test_sha256=TEST_MEMBER_SHA,test_bytes=TEST_MEMBER_BYTES,predeclaration_sha256=PREDECLARATION_SHA,native_a_terminal_sha256=NATIVE_A_TERMINAL_SHA)
NATIVE_A_APPROVED=True
PHASE='bootstrap'
def require(x):
    if not x:raise ValueError('Exact reviewed heldout evidence required')
def valid_sha(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def admit():
    p=APPROVED_HOLDOUT
    require(NATIVE_A_APPROVED is True and isinstance(p,dict) and set(p)=={'test_sha256','test_bytes','predeclaration_sha256','native_a_terminal_sha256'})
    require((p['test_sha256'],p['test_bytes'],p['predeclaration_sha256'],p['native_a_terminal_sha256'])==(TEST_MEMBER_SHA,TEST_MEMBER_BYTES,PREDECLARATION_SHA,NATIVE_A_TERMINAL_SHA))
    return p

def verified_module(path,pin,name):
    size,sha=pin;require(path.resolve()==path)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        st=os.fstat(f.fileno());raw=f.read(size+1);after=os.fstat(f.fileno());ls=path.lstat()
        def ident(x):return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns,x.st_uid,x.st_mode,x.st_nlink)
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and not st.st_mode&0o022 and len(raw)==size and hashlib.sha256(raw).hexdigest()==sha and ident(st)==ident(after)==ident(ls))
    mod=types.ModuleType(name);mod.__file__=str(path);exec(compile(raw,str(path),'exec'),mod.__dict__);return mod

def common_source():
    a=verified_module(ROOT/'scripts/evaluate_standard_v1_a.py',BASE_A_SOURCE,'v1_a_reference')
    m=verified_module(ROOT/'scripts/evaluate_standard_matched.py',BASE_C_D_SOURCE,'standard_matched_common')
    require(m.PROTOCOL_SHA256==PROTOCOL and m.CHECKSUMS==CHECKSUMS and m.STATS==STATS)
    return a,m

def native_loader_source():
    a=verified_module(ROOT/'scripts/evaluate_standard_v1_a_native.py',BASE_NATIVE_A_SOURCE,'native_v1_direct_reference')
    require(a.NATIVE_CUDA_APPROVED is True)
    return a

def test_metadata(data,pin,m):
    # Only exact four file roster; no train/val bytes. Actual test not opened
    # until all prior admission/selection/metadata checks succeed.
    from rtttl_gen.family_gate import real_training_family_count
    m.private_dir(data);require({p.name for p in data.iterdir()}=={'checksums.json','stats.json','manifest.jsonl','test.jsonl'})
    checks=json.loads(m.pinned_bytes(data/'checksums.json',CHECKSUMS,65536));require(set(checks)=={'stats.json','manifest.jsonl','val.jsonl','train.jsonl','audit.jsonl','tokenizer.json','test.jsonl'} and all(valid_sha(x) for x in checks.values()) and checks['stats.json']==STATS and checks['manifest.jsonl']==MANIFEST and checks['val.jsonl']==VAL and checks['test.jsonl']==pin['test_sha256'])
    stats=json.loads(m.pinned_bytes(data/'stats.json',STATS,65536));require(stats.get('schema')=='rtttl-v2-release-dataset-v1' and stats.get('fixture_only') is False and stats.get('release_dataset_eligible') is True and stats.get('leakage_checks_passed') is True and stats.get('independent_real_families')==143 and all((stats['split_counts'][k]['families'],stats['split_counts'][k]['events'])==v for k,v in (('train',(101,8985)),('val',(19,1850)),('test',(23,1939)))))
    manifest=[json.loads(line) for line in m.pinned_bytes(data/'manifest.jsonl',MANIFEST,1024**2).splitlines()];require(real_training_family_count(manifest,stats)==101 and not any(x.get('status')=='synthetic_retained' for x in manifest))
    refs={x['id']:x for x in manifest if x.get('status')=='retained' and x.get('split')=='test'};require(len(refs)==FAMILIES and len({x['family_id'] for x in refs.values()})==FAMILIES)
    return checks,stats,refs

def read_test(data,pin,refs,m):
    from rtttl_gen.rtttl import song_from_dict
    raw=m.pinned_bytes(data/'test.jsonl',pin['test_sha256'],pin['test_bytes']);require(len(raw)==pin['test_bytes'])
    rows=[json.loads(x) for x in raw.splitlines()];seen=set();songs=[]
    for row in rows:
        ident=row.get('id');ref=refs.get(ident);p=row.get('provenance',{})
        require(ref is not None and ident not in seen and row.get('family_id')==ref['family_id'] and row.get('source')==ref.get('source_id') and valid_sha(row.get('source_sha256')) and p.get('normalized_id')==ref['normalized_id'] and p.get('synthetic') is False)
        seen.add(ident);songs.append(song_from_dict(row['song']))
    require(seen==set(refs) and len(songs)==FAMILIES and sum(len(s.events) for s in songs)==EVENTS and min(len(s.events) for s in songs)>0)
    return songs

def finite(x):return type(x) in (int,float) and math.isfinite(x) and x>=0

def paired_summary(rows_a,rows_d,*,replicates=10000,seed=20261226):
    """Rows are ordered scalar in-memory family outputs. Never return them."""
    require(len(rows_a)==len(rows_d)>0 and type(replicates) is int and replicates>0 and type(seed) is int)
    keys=('raw_joint_nll_nats','legal_joint_nll_nats')
    for a,d in zip(rows_a,rows_d):
        require(all(type(a[k]) is int and type(d[k]) is int and a[k]==d[k] and a[k]>0 for k in ('events','endings','windows')) and a['endings']==1 and all(finite(x[k]) for x in (a,d) for k in keys) and all(x['legal_joint_nll_nats']<=x['raw_joint_nll_nats']+1e-5 for x in (a,d)))
    n=len(rows_a);events=sum(a['events'] for a in rows_a);windows=sum(a['windows'] for a in rows_a);ln2=math.log(2)
    arms={}
    for arm,rows in (('A',rows_a),('D',rows_d)):
        raw=math.fsum(x[keys[0]] for x in rows);legal=math.fsum(x[keys[1]] for x in rows)
        arms[arm]=dict(raw_joint_nll_nats=raw,legal_joint_nll_nats=legal,raw_bits_per_event=raw/ln2/events,legal_bits_per_event=legal/ln2/events,illegal_mass_penalty_bits_per_event=max(0.,raw-legal)/ln2/events)
    # Identical resampled paired family indices for both raw and legal.
    differences=[(a['events'],d[keys[0]]-a[keys[0]],d[keys[1]]-a[keys[1]]) for a,d in zip(rows_a,rows_d)]
    rnd=random.Random(seed);samples=[[],[]]
    for _ in range(replicates):
        draw=[differences[rnd.randrange(n)] for _ in range(n)];den=sum(x[0] for x in draw)*ln2
        for i in range(2):samples[i].append(math.fsum(x[i+1] for x in draw)/den)
    def quantile(values,q):
        values=sorted(values);at=(len(values)-1)*q;i=int(at);return values[i] if i==len(values)-1 else values[i]+(at-i)*(values[i+1]-values[i])
    delta={}
    for i,name in enumerate(('raw','legal')):
        point=arms['D'][name+'_bits_per_event']-arms['A'][name+'_bits_per_event'];delta[name]=dict(d_minus_a_bits_per_event=point,paired_family_bootstrap_percentile_95=[quantile(samples[i],.025),quantile(samples[i],.975)])
    return dict(families=n,events=events,endings=n,windows=windows,arms=arms,delta=delta,bootstrap_replicates=replicates,bootstrap_seed=seed,ci_scope='descriptive family-cluster percentile; not a release/noninferiority criterion')

def prior_terminal_expected(arm):
    clean=dict(status='verified-owned-standard-matched-validation-terminal',arm=arm,exit_status=0,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,gpu_compute_process_count=0,release_authorized=False,generated_output=False)
    if arm=='A':return dict(clean,source_commit=NATIVE_A_SOURCE,source_tree=NATIVE_A_TREE,cpu_reference_sha256='09c286653023015a7268bbbb6768d22832bc77168e6711e81b941d664eae9aee',artifact_sha256='80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667',provisional_sha256=NATIVE_A_RESULT_SHA,unit='rtttl-v2-standard-matched-a-20261226t1425z.service',invocation_id=NATIVE_A_INVOCATION,verified_at='2026-12-26T14:29:07.657682+00:00')
    require(arm=='D');return dict(clean,source_commit=D_MATCHED_SOURCE,source_tree=D_MATCHED_TREE,prior_segment_terminal_sha256=D_PIN['terminal_sha256'],selected_checkpoint_sha256=D_PIN['best_sha256'],selected_step=232,provisional_sha256=D_MATCHED_VALIDATION_RESULT,unit='rtttl-v2-standard-matched-d-20261226t1148z.service',invocation_id='27fa47445a3f40d289ca4228bc32894b',verified_at='2026-12-26T13:55:48.726688+00:00')

def exact_terminal(t,arm):
    ref=prior_terminal_expected(arm);require(isinstance(t,dict) and set(t)==set(ref) and all(type(t[k]) is type(v) and t[k]==v for k,v in ref.items()))

def verify_native_a_prior(a,pin,m):
    require(pin['native_a_terminal_sha256']==NATIVE_A_TERMINAL_SHA and a.native_a_terminal==NATIVE_A_TERMINAL and a.native_a_result==NATIVE_A_RESULT and a.d_matched_terminal==D_MATCHED_TERMINAL and a.d_matched_result==D_MATCHED_RESULT)
    for arm,path,sha,size in (('A',a.native_a_terminal,NATIVE_A_TERMINAL_SHA,802),('D',a.d_matched_terminal,D_MATCHED_VALIDATION_TERMINAL,842)):
        raw=m.pinned_bytes(path,sha,65536);require(len(raw)==size);exact_terminal(json.loads(raw),arm)
    # Result byte counts were not observed. Stable nofollow bounded read + exact
    # independent SHA is required; never invent an expected byte count.
    ar=json.loads(m.pinned_bytes(a.native_a_result,NATIVE_A_RESULT_SHA,65536));dr=json.loads(m.pinned_bytes(a.d_matched_result,D_MATCHED_VALIDATION_RESULT,65536));verify_matched_results(ar,dr,m)

def verify_matched_results(ar,dr,m):
    akeys={'actual_device','arm','artifact_io','artifact_revision','artifact_sha256','baseline_scope','checksums_sha256','cpu_reference_sha256','final_test_opened','free_gpu_bytes_before','generated_output','gpu_memory_identity','guard_terminal_verified','independent_holdout','legacy_training_membership','metrics','official_ranking','parameters','peak_allocated_bytes','peak_reserved_bytes','precision','process_peak_rss_bytes','production_source_commit','protocol_sha256','release_authorized','runtime','schema','seconds','source_commit','stats_sha256','validation_sha256','validation_used_for_selection'}
    dkeys={'schema','arm','source_commit','validation_sha256','checksums_sha256','stats_sha256','protocol_sha256','metrics','parameters','precision','actual_device','runtime','gpu_memory_identity','free_gpu_bytes_before','peak_allocated_bytes','peak_reserved_bytes','seconds','provenance','release_authorized','official_ranking','final_test_opened','generated_output','guard_terminal_verified'}
    require(set(ar)==akeys and set(dr)==dkeys)
    for arm,r,source,params,raw,legal in (('A',ar,NATIVE_A_SOURCE,2009472,5.203938566478962,5.183992452214102),('D',dr,D_MATCHED_SOURCE,1970943,5.066197146012769,5.066197146012769)):
        require(r['arm']==arm and r['source_commit']==source and r['validation_sha256']==VAL and r['checksums_sha256']==CHECKSUMS and r['stats_sha256']==STATS and r['protocol_sha256']==PROTOCOL and r['parameters']==params and r['actual_device']=='cuda:0' and r['precision']=='fp32' and all(r[k] is False for k in ('release_authorized','official_ranking','final_test_opened','generated_output','guard_terminal_verified')))
        metric=r['metrics'];require(metric['protocol_sha256']==PROTOCOL and (metric['events'],metric['endings'],metric['windows'])==(1850,19,24) and metric['raw_bits_per_event']==raw and metric['legal_bits_per_event']==legal and metric['representation']==('v1' if arm=='A' else 'compound') and metric['generated_output'] is False and metric['release_authorized'] is False)
    require(ar['schema']=='rtttl-standard-matched-v1-a-native-validation-v1' and ar['artifact_io']=='linux-odirect-sha256-v1-safetensors-bytes' and ar['artifact_revision']=='6b703647b135f1e857bf6e77b1d751cd3c137b23' and ar['artifact_sha256']=={'config.json':'2655cd771357e4d568c0191991f7aa2c5175c4863e5f5f182d7842aa845eda46','tokenizer.json':'0d294b28e14689544db7ab74f690e432f5dd02bb7dbcfc620b0f5937fe31252b','model.safetensors':'80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667'} and ar['cpu_reference_sha256']==prior_terminal_expected('A')['cpu_reference_sha256'] and ar['production_source_commit']=='0b327f313afb2dc5481d96b8cd4e36b249da98da' and ar['runtime']==dict(torch='2.13.0+cu126',cuda='12.6',safetensors='0.8.0',compute=[7,5]) and ar['legacy_training_membership']=='unknown' and ar['independent_holdout'] is False and ar['validation_used_for_selection'] is False)
    require(dr['schema']=='rtttl-standard-matched-validation-v1' and dr['runtime']==dict(torch='2.13.0+cu126',cuda='12.6',compute=[7,5]) and dr['provenance']['terminal_sha256']==D_PIN['terminal_sha256'] and dr['provenance']['artifact_sha256']==D_PIN['best_sha256'] and dr['provenance']['selected_step']==232 and dr['provenance']['selection']=='best' and dr['provenance']['validation_used_for_selection'] is True and dr['provenance']['independent_holdout'] is False and dr['provenance']['checkpoint_io']=='linux-odirect-sha256-v1' and (dr['provenance']['training_source_commit'],dr['provenance']['training_source_tree'])==m.SOURCES['D'])

def score_families(model,songs,rep,device,scorer):
    """Exact original scorer per family; scalar nats only, no identifiers."""
    rows=[]
    for song in songs:
        metric=scorer(model,[song],representation=rep,device=device,batch_size=4)
        require(metric.get('protocol_sha256')==PROTOCOL and metric.get('representation')==rep and metric.get('events')==len(song.events) and metric.get('endings')==1 and metric.get('windows')==math.ceil(len(song.events)/127) and metric.get('generated_output') is False and metric.get('release_authorized') is False)
        rows.append({k:metric[k] for k in ('events','endings','windows','raw_joint_nll_nats','legal_joint_nll_nats')})
    return rows

def evaluate(a):
    global PHASE
    PHASE='arguments';pin=admit();require(all((a.model_dir,a.data,a.output,a.run,a.terminal,a.native_a_terminal,a.native_a_result,a.d_matched_terminal,a.d_matched_result)))
    PHASE='source-identity';baseline,m=common_source();direct_a=native_loader_source();require(direct_a.ARTIFACTS==baseline.ARTIFACTS);source=m.clean_source_commit(ROOT)
    PHASE='native-a-prior';verify_native_a_prior(a,pin,m)
    PHASE='native-import';import torch,safetensors
    from rtttl_gen.compound_training import run_lock,_atomic_json
    from rtttl_gen.compound_model import CompoundTransformer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    PHASE='native-device';require(torch.__version__=='2.13.0+cu126' and torch.version.cuda=='12.6' and safetensors.__version__=='0.8.0' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5) and 'sm_75' in torch.cuda.get_arch_list());device=torch.device('cuda:0');memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    PHASE='output-admission';m.private_dir(a.model_dir);m.private_dir(a.data);m.private_dir(a.run);m.private_dir(a.output.parent)
    require(a.run==Path('/home/fred/experiments/rtttl-v2-standard-d-20261226t1111z/durable-runs/standard-D-20261226t1111z') and a.terminal==Path('/home/fred/experiments/rtttl-v2-standard-d-resume-20261226t1125z/outer/output/standard-segment-terminal.json') and a.output.is_absolute() and a.output.resolve()==a.output and not a.output.exists() and not any(a.output.is_relative_to(p) or p.is_relative_to(a.output) for p in (a.model_dir,a.data,a.run,ROOT)))
    PHASE='test-metadata';checks,stats,refs=test_metadata(a.data,pin,m)
    PHASE='configuration';require({p.name for p in a.model_dir.iterdir()}==set(baseline.ARTIFACTS))
    for name in ('config.json','tokenizer.json'):
        size,sha=baseline.ARTIFACTS[name];require(len(m.pinned_bytes(a.model_dir/name,sha,size))==size)
    config=json.loads(m.pinned_bytes(a.model_dir/'config.json',baseline.ARTIFACTS['config.json'][1],118));tok=json.loads(m.pinned_bytes(a.model_dir/'tokenizer.json',baseline.ARTIFACTS['tokenizer.json'][1],16081));require(config==baseline.CONFIG and tok==EventTokenizer().to_dict())
    dname,dsha,dparams,_=m.CONFIGS['D'];dpath=ROOT/'configs'/dname;require(m.sha_file(dpath)==dsha);dcfg=json.loads(dpath.read_text())
    PHASE='checkpoint-admission';arg=types.SimpleNamespace(arm='D',run=a.run,terminal=a.terminal,terminal_sha256=D_PIN['terminal_sha256'],artifact_sha256=D_PIN['best_sha256'])
    def device_model(model,params):
        require(model.parameter_count()==params and all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in model.parameters()));model.to(device).eval();require(all(p.device.type=='cuda' and p.dtype==torch.float32 for p in model.parameters()));return model
    with run_lock(a.run):
        r,identity,p,t=m.verify_selected(arg,D_PIN,checks,stats,dcfg)
        PHASE='a-model-load';amodel=TransformerLM(**config);weight=a.model_dir/'model.safetensors';raw=direct_a.direct_bytes(weight,*baseline.ARTIFACTS['model.safetensors']);direct_a.load_exact_tied_v1(amodel,raw);del raw;amodel=device_model(amodel,2009472)
        PHASE='test-read';songs=read_test(a.data,pin,refs,m)
        PHASE='a-scoring';torch.cuda.synchronize();start=time.monotonic();arows=score_families(amodel,songs,'v1',device,evaluate_matched);torch.cuda.synchronize();a_seconds=time.monotonic()-start;del amodel;gc.collect();torch.cuda.empty_cache()
        PHASE='d-model-load';state=m.load_owned_state(a.run/p['file'],p,identity,D_PIN['checkpoint_bytes']);dmodel=CompoundTransformer(**dcfg['model']);dmodel.load_state_dict(state['model'],strict=True);del state;dmodel=device_model(dmodel,dparams)
        PHASE='d-scoring';torch.cuda.synchronize();start=time.monotonic();drows=score_families(dmodel,songs,'compound',device,evaluate_matched);torch.cuda.synchronize();d_seconds=time.monotonic()-start;del dmodel;gc.collect();torch.cuda.empty_cache()
        PHASE='aggregate';summary=paired_summary(arows,drows);require((summary['families'],summary['events'],summary['endings'],summary['windows'])==(FAMILIES,EVENTS,FAMILIES,sum(math.ceil(len(s.events)/127) for s in songs)))
        report=dict(schema='rtttl-standard-heldout-paired-validation-receipt-v1',phase='final-test-likelihood-only',source_commit=source,predeclaration=PREDECLARATION,predeclaration_sha256=PREDECLARATION_SHA,protocol_sha256=PROTOCOL,checksums_sha256=CHECKSUMS,test_sha256=pin['test_sha256'],d_training_terminal_sha256=D_PIN['terminal_sha256'],d_matched_validation_terminal_sha256=D_MATCHED_VALIDATION_TERMINAL,d_matched_validation_result_sha256=D_MATCHED_VALIDATION_RESULT,d_best_sha256=D_PIN['best_sha256'],d_best_step=232,a_numeric_artifacts={k:v[1] for k,v in baseline.ARTIFACTS.items()},a_native_reference_terminal_sha256=pin['native_a_terminal_sha256'],a_native_reference_result_sha256=NATIVE_A_RESULT_SHA,a_artifact_io='linux-odirect-sha256-v1-safetensors-bytes',legacy_training_membership='unknown',v2_split_independent=True,v1_independent_holdout=False,actual_device='cuda:0',precision='fp32',runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,compute=[7,5]),gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),seconds=dict(a=a_seconds,d=d_seconds),metrics=summary,generated_output=False,test_used_for_selection=False,official_ranking=False,release_authorized=False,guard_terminal_verified=False)
        PHASE='result-write';a.output.mkdir(mode=0o700);_atomic_json(a.output/'heldout-likelihood.json',report);print(json.dumps(dict(status='provisional-heldout-likelihood-only',receipt_sha256=m.sha_file(a.output/'heldout-likelihood.json'),generated_output=False,release_authorized=False,guard_terminal_verified=False)))

def main():
    global PHASE
    try:
        p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--plan',action='store_true');mode.add_argument('--execute',action='store_true')
        for k in ('model-dir','data','output','run','terminal','native-a-terminal','native-a-result','d-matched-terminal','d-matched-result'):p.add_argument('--'+k,type=Path)
        a=p.parse_args();PHASE='arguments'
        if a.plan:
            print(json.dumps(dict(status='plan-only',predeclaration=PREDECLARATION,predeclaration_sha256=PREDECLARATION_SHA,actual_execution=False,holdout_approved=True,families=FAMILIES,events=EVENTS,endings=FAMILIES,windows=None,final_test_opened=False,generated_output=False,release_authorized=False)));return 0
        evaluate(a);return 0
    except Exception as exc:
        cat=next((v for k,v in ((ImportError,'import'),(OSError,'os'),(ValueError,'validation'),(RuntimeError,'runtime'),(KeyError,'key'),(TypeError,'type'),(MemoryError,'memory')) if isinstance(exc,k)),'unexpected');print(json.dumps(dict(schema='rtttl-heldout-child-withheld-v1',status='withheld',phase=PHASE,category=cat,actual_native_proof=False,generated_output=False,release_authorized=False)));return 2
if __name__=='__main__':sys.exit(main())
