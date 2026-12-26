#!/usr/bin/env python3
"""Exact native SM75 V1 A teacher-forced scalar validation; no generated output."""
import argparse,hashlib,json,math,os,resource,stat,sys,time,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SIBLING_SHA='aa83eda3ce85f0bba9ac52f46989b762ac0fc4be757eb8676ef189dc9f6db510'
SIBLING_BYTES=19009
ARTIFACT_REVISION='6b703647b135f1e857bf6e77b1d751cd3c137b23'
V1_SOURCE='0b327f313afb2dc5481d96b8cd4e36b249da98da'
ARTIFACTS={'config.json':(118,'2655cd771357e4d568c0191991f7aa2c5175c4863e5f5f182d7842aa845eda46'),'tokenizer.json':(16081,'0d294b28e14689544db7ab74f690e432f5dd02bb7dbcfc620b0f5937fe31252b'),'model.safetensors':(8042632,'80ca4903e453d84ced365107869b696722afc614b8a4b157023db01f451eb667')}
VAL='b9793b5b14e291da72d50258a7954b2f841285c797e705c9f8f4fb4d52228cb2'
MANIFEST='ffdec0d8ee27c35ab8352bcb67884ef9a4f722ca885c11f4ee06b39883e72880'
CONFIG={'vocab_size':940,'context_length':256,'d_model':192,'n_layers':4,'n_heads':6,'dropout':.1}
# Separate native-only source candidate; physical launch requires an exact reviewed external guard.
NATIVE_CUDA_APPROVED=True
CPU_REFERENCE_SHA="09c286653023015a7268bbbb6768d22832bc77168e6711e81b941d664eae9aee"
PHASE='bootstrap'
def require(ok):
    if not ok:raise ValueError('Exact V1 A validation evidence required')
def owned_source(path):
    require(path.resolve()==path)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        st=os.fstat(f.fileno());raw=f.read(SIBLING_BYTES+1);end=os.fstat(f.fileno());ls=path.lstat()
        def identity(x):return (x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns,x.st_uid,x.st_mode,x.st_nlink)
        require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and not st.st_mode&0o022 and len(raw)==SIBLING_BYTES and hashlib.sha256(raw).hexdigest()==SIBLING_SHA and identity(st)==identity(end)==identity(ls))
    common=types.ModuleType('standard_matched_common');common.__file__=str(path);exec(compile(raw,str(path),'exec'),common.__dict__)
    return common

def direct_bytes(path,size,sha):
    from rtttl_gen.checkpoint_direct import DirectReader,owned_stat
    require(path.is_absolute() and path.resolve()==path and type(size) is int and 0<size<=8042632)
    st=path.lstat();require(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1 and stat.S_IMODE(st.st_mode)==0o600 and st.st_size==size)
    with DirectReader(path) as reader:
        require(owned_stat(st)==owned_stat(reader.identity));raw=reader.read(size)
        require(len(raw)==size and hashlib.sha256(raw).hexdigest()==sha);reader.verify_unchanged()
    return raw

def load_exact_tied_v1(model,raw):
    # Safetensors bytes only, no pickle, memory map, pathname load or fallback.
    # V1 release save_model stores exactly one of its known tied parameters.
    import torch
    from safetensors.torch import load
    state=load(raw);expected=model.state_dict();aliases={'lm_head.weight','token_embedding.weight'}
    require(model.lm_head.weight is model.token_embedding.weight and len(set(state)&aliases)==1 and set(state)==set(expected)-(aliases-set(state)))
    kept=next(iter(set(state)&aliases));missing=next(iter(aliases-set(state)));state[missing]=state[kept]
    require(set(state)==set(expected) and all(t.dtype==torch.float32 and t.device.type=='cpu' and t.shape==expected[k].shape and bool(torch.isfinite(t).all()) for k,t in state.items()))
    model.load_state_dict(state,strict=True);require(model.lm_head.weight is model.token_embedding.weight)

def execute(a,m):
    global PHASE
    PHASE='arguments';require(a.device=='cuda' and NATIVE_CUDA_APPROVED and all((a.model_dir,a.data,a.output)))
    PHASE='source-identity';source=m.clean_source_commit(ROOT)
    PHASE='output-admission';m.private_dir(a.model_dir);m.private_dir(a.data);m.private_dir(a.output.parent);require(a.output.is_absolute() and a.output.resolve()==a.output and not a.output.exists() and not any(a.output.is_relative_to(p) or p.is_relative_to(a.output) for p in (a.model_dir,a.data,ROOT)))
    PHASE='validation-corpus';songs,checks,stats,windows=m.read_val(a.data);require(checks['val.jsonl']==VAL and checks['manifest.jsonl']==MANIFEST and windows==24)
    PHASE='configuration';require({p.name for p in a.model_dir.iterdir()}==set(ARTIFACTS))
    for name in ('config.json','tokenizer.json'):
        size,sha=ARTIFACTS[name];require(len(m.pinned_bytes(a.model_dir/name,sha,size))==size)
    config=json.loads(m.pinned_bytes(a.model_dir/'config.json',ARTIFACTS['config.json'][1],118));tok=json.loads(m.pinned_bytes(a.model_dir/'tokenizer.json',ARTIFACTS['tokenizer.json'][1],16081))
    PHASE='native-import'
    import torch,safetensors
    from rtttl_gen.tokenizer import EventTokenizer
    from rtttl_gen.transformer import TransformerLM
    from rtttl_gen.matched_likelihood import evaluate_matched
    from rtttl_gen.compound_training import _atomic_json
    require(config==CONFIG and tok==EventTokenizer().to_dict() and safetensors.__version__=='0.8.0')
    PHASE='native-device';require(torch.__version__=='2.13.0+cu126' and torch.version.cuda=='12.6' and torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5) and 'sm_75' in torch.cuda.get_arch_list())
    from rtttl_gen.native_fp16_smoke import cuda_memory_identity
    device=torch.device('cuda:0');memory,free=cuda_memory_identity(device);torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(42)
    PHASE='model-load';model=TransformerLM(**config);weight=a.model_dir/'model.safetensors';raw=direct_bytes(weight,*ARTIFACTS['model.safetensors']);load_exact_tied_v1(model,raw);del raw
    require(model.parameter_count()==2009472 and model.lm_head.weight is model.token_embedding.weight and all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in model.parameters()))
    PHASE='evaluation-setup';model.to(device).eval();require(all(p.device.type==a.device and p.dtype==torch.float32 for p in model.parameters()))
    PHASE='scoring';torch.cuda.synchronize();start=time.monotonic()
    metrics=evaluate_matched(model,songs,representation='v1',device=device,batch_size=4)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start;require((metrics['events'],metrics['endings'],metrics['windows'])==(1850,19,24) and metrics['protocol_sha256']==m.PROTOCOL_SHA256 and metrics['generated_output'] is False and metrics['release_authorized'] is False and math.isfinite(elapsed))
    report=dict(schema='rtttl-standard-matched-v1-a-native-validation-v1',arm='A',source_commit=source,production_source_commit=V1_SOURCE,artifact_revision=ARTIFACT_REVISION,cpu_reference_sha256=CPU_REFERENCE_SHA,artifact_io='linux-odirect-sha256-v1-safetensors-bytes',artifact_sha256={k:v[1] for k,v in ARTIFACTS.items()},validation_sha256=VAL,checksums_sha256=m.CHECKSUMS,stats_sha256=m.STATS,protocol_sha256=m.PROTOCOL_SHA256,metrics=metrics,parameters=2009472,precision='fp32',actual_device=str(device),runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,safetensors=safetensors.__version__,compute=[7,5]),gpu_memory_identity=memory,free_gpu_bytes_before=free,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=elapsed,legacy_training_membership='unknown',independent_holdout=False,validation_used_for_selection=False,baseline_scope='A original V1 weights only; raw and legal teacher-forced likelihood, not sampled A/B comparison',release_authorized=False,official_ranking=False,final_test_opened=False,generated_output=False,guard_terminal_verified=False)
    PHASE='result-write';a.output.mkdir(mode=0o700);_atomic_json(a.output/'matched-validation.json',report)
    print(json.dumps(dict(status='provisional-v1-a-native-scalar-validation',receipt_sha256=m.sha_file(a.output/'matched-validation.json'),actual_device=str(device),generated_output=False,release_authorized=False,guard_terminal_verified=False)))

def main():
    global PHASE
    try:
        p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--plan',action='store_true');mode.add_argument('--execute',action='store_true');p.add_argument('--device',choices=('cpu','cuda'),required=True)
        for k in ('model-dir','data','output'):p.add_argument('--'+k,type=Path)
        a=p.parse_args();PHASE='arguments'
        if a.plan:
            print(json.dumps(dict(status='plan-only',arm='A',device=a.device,device_approved=a.device=='cuda' and NATIVE_CUDA_APPROVED,actual_execution=False,events=1850,endings=19,windows=24,generated_output=False,release_authorized=False,final_test_opened=False)));return 0
        m=owned_source(ROOT/'scripts/evaluate_standard_matched.py');execute(a,m);return 0
    except Exception as exc:
        categories={ImportError:'import',OSError:'os',ValueError:'validation',RuntimeError:'runtime',KeyError:'key',TypeError:'type',MemoryError:'memory'}
        category=next((v for k,v in categories.items() if isinstance(exc,k)),'unexpected')
        print(json.dumps(dict(schema='rtttl-matched-child-withheld-v1',status='withheld',phase=PHASE,category=category,actual_native_proof=False,generated_output=False,release_authorized=False)));return 2
if __name__=='__main__':sys.exit(main())
