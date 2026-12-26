"""Pure numeric paired heldout predeclaration and fail-closed gate tests."""
import importlib.util,json,math,subprocess,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1];script=ROOT/'scripts/evaluate_standard_heldout.py'
spec=importlib.util.spec_from_file_location('heldout',script);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_isolated_plan_and_closed_gate():
    p=json.loads(subprocess.check_output([sys.executable,'-I','-B',str(script),'--plan'],text=True));assert p['predeclaration_sha256']==m.PREDECLARATION_SHA and p['holdout_approved'] and (p['families'],p['events'],p['endings'])==(23,1939,23) and p['windows'] is None and not p['final_test_opened']
    r=subprocess.run([sys.executable,'-I','-B',str(script),'--execute','--data','/private/never-read'],capture_output=True,text=True);assert r.returncode==2 and not r.stderr and json.loads(r.stdout)['phase']=='arguments'
    assert m.admit()['test_bytes']==131156
    a,common=m.common_source();assert common.PROTOCOL_SHA256==m.PROTOCOL and a.NATIVE_CUDA_APPROVED is False

def row(n,raw,legal,win=1):return dict(events=n,endings=1,windows=win,raw_joint_nll_nats=raw*math.log(2)*n,legal_joint_nll_nats=legal*math.log(2)*n)
def test_constant_family_delta_and_event_weighting():
    a=[row(1,4,3),row(9,2,1)];d=[row(1,3,2),row(9,1,0)]
    r=m.paired_summary(a,d,replicates=1000,seed=42);assert (r['families'],r['events'],r['endings'],r['windows'])==(2,10,2,2)
    assert r['arms']['A']['raw_bits_per_event']==pytest.approx(2.2);assert r['delta']['raw']['d_minus_a_bits_per_event']==pytest.approx(-1);assert r['delta']['raw']['paired_family_bootstrap_percentile_95']==pytest.approx([-1,-1]);assert r==m.paired_summary(a,d,replicates=1000,seed=42)
    assert set(r)=={'families','events','endings','windows','arms','delta','bootstrap_replicates','bootstrap_seed','ci_scope'}
def test_cluster_uncertainty_and_unpaired_refusals():
    a=[row(10,2,1),row(20,2,1)];d=[row(10,3,2),row(20,1,0)]
    r=m.paired_summary(a,d,replicates=1000,seed=42);assert r['delta']['raw']['d_minus_a_bits_per_event']==pytest.approx(-1/3);assert r['delta']['raw']['paired_family_bootstrap_percentile_95']==pytest.approx([-1,1])
    for bad in ([d[0]], [dict(d[0],events=9),d[1]], [dict(d[0],raw_joint_nll_nats=float('nan')),d[1]], [dict(d[0],endings=2),d[1]]):
        with pytest.raises(ValueError):m.paired_summary(a,bad,replicates=10)
def test_pin_alone_cannot_open_test(monkeypatch):
    monkeypatch.setattr(m,'APPROVED_HOLDOUT',None)
    with pytest.raises(ValueError):m.admit()
    monkeypatch.setattr(m,'APPROVED_HOLDOUT',dict(test_sha256='a'*64,test_bytes=100,predeclaration_sha256=m.PREDECLARATION_SHA,native_a_terminal_sha256='b'*64))
    with pytest.raises(ValueError):m.admit()
    # Synthetic admission projection only, no actual test files or device.
    monkeypatch.setattr(m,'APPROVED_HOLDOUT',dict(test_sha256=m.TEST_MEMBER_SHA,test_bytes=m.TEST_MEMBER_BYTES,predeclaration_sha256=m.PREDECLARATION_SHA,native_a_terminal_sha256=m.NATIVE_A_TERMINAL_SHA));assert m.admit()['test_bytes']==131156
    monkeypatch.setattr(m,'NATIVE_A_APPROVED',False)
    with pytest.raises(ValueError):m.admit()

def test_exact_predeclared_terminal_pins_and_direct_loader():
    for arm in ('A','D'):
        t=m.prior_terminal_expected(arm);m.exact_terminal(t,arm)
        for field,value in [('exit_status',False),('scope_absent',False),('global_swapout_delta',1),('provisional_sha256','a'*64),('source_commit','f'*40)]:
            with pytest.raises(ValueError):m.exact_terminal(dict(t,**{field:value}),arm)
    assert m.native_loader_source().NATIVE_CUDA_APPROVED
    assert m.PREDECLARATION_SHA=='fdb2954f0c840a76ce34a5f802b851b5ef1d43ca31f556175edcd3eccc3f300b'

def test_family_scoring_no_id_or_notes_returned():
    from types import SimpleNamespace
    songs=[SimpleNamespace(events=[None]*128),SimpleNamespace(events=[None]*5)]
    def mocked(model,items,*,representation,device,batch_size):
        n=len(items[0].events);return dict(protocol_sha256=m.PROTOCOL,representation=representation,events=n,endings=1,windows=math.ceil(n/127),generated_output=False,release_authorized=False,raw_joint_nll_nats=2.,legal_joint_nll_nats=1.,unused_id='inert-fixture')
    rows=m.score_families(None,songs,'v1','cpu',mocked);assert [r['windows'] for r in rows]==[2,1] and all(set(r)=={'events','endings','windows','raw_joint_nll_nats','legal_joint_nll_nats'} for r in rows)
