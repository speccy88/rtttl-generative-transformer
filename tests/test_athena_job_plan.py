"""Pure plan-only tests. No device detection or subprocess dispatch."""
import importlib.util
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("plan_athena",ROOT/"scripts/prepare_athena_jobs.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def plan(corpus=None,native=None):
    return m.plan(source_commit="a"*40,source_tree="b"*40,source_root="/private/source",python_path="/private/env/bin/python",private_root="/private/runs",data_root="/private/data",corpus=corpus,native=native)
def test_missing_data_and_native_smoke_block_all_jobs():
    r=plan();assert not r["actual_dispatch"] and not r["launch_authorized"]
    assert [j["arm"] for j in r["jobs"]]==["C","D","E","F"]
    assert all(j["status"]=="blocked" and "proposed_argv" not in j for j in r["jobs"])
    assert r["parallel_gpu_jobs"]==1
def test_fp32_smoke_cannot_authorize_fp16_training():
    smoke=dict(status="verified-cuda-fp32-optimizer",torch="2.13.0+cu126",cuda="12.6",compute_capability=[7,5],arch_list=["sm_75"],optimizer_updated=True,cpu_fp32_reference_matched=True,
               global_swapout_delta=0,final_gpu_compute_processes=0,loss=.1,manifest_sha=m.SM75_WHEEL_MANIFEST_SHA,peak_allocated_bytes=1024,peak_reserved_bytes=2048)
    terminal=dict(status="verified-owned-smoke-terminal",scope_absent=True,cgroup_absent=True,global_swapout_delta=0,provisional_sha256="b"*64,exit_status=0,invocation_id="a"*32,unit="rtttl-v2-bootstrap-smoke-fixture.service")
    n=m.verify_fp32_smoke(smoke,terminal,"b"*64);assert n["fp32_verified"] and not n["fp16_verified"]
    r=plan(dict(independent_real_families=200,independent_real_training_families=120,checksums_sha256="c"*64),n)
    assert all(j["blockers"]==["separate-native-fp16-autocast-scaler-proof"] for j in r["jobs"])
    for bad in (dict(terminal,scope_absent=False),dict(terminal,global_swapout_delta=1),dict(terminal,provisional_sha256="c"*64),dict(terminal,exit_status=1),dict(terminal,invocation_id="invalid")):
        with pytest.raises(ValueError):m.verify_fp32_smoke(smoke,bad,"b"*64)
def test_numeric_plan_fixture_prereq_allows_only_proposed_argv_not_launch():
    r=plan(dict(independent_real_families=200,independent_real_training_families=120,checksums_sha256="c"*64),dict(fp32_verified=True,fp16_verified=True))
    assert all(j["status"]=="ready-for-independent-native-review" for j in r["jobs"])
    assert all(j["proposed_argv"][-2:]==["--stop-after-steps","200"] and not j["actual_launch"] for j in r["jobs"])
    assert not r["launch_authorized"]

def test_fp16_receipt_requires_actual_device_dtype_optimizer_and_independent_terminal():
    native=dict(fp32_verified=True,fp16_verified=False,smoke_sha256="2"*64)
    s=dict(schema="rtttl-native-fp16-smoke-v2",status="verified-cuda-fp16-autocast-scaler",source_commit="a"*40,source_tree="b"*40,
        torch=m.SM75_TORCH,cuda="12.6",compute_capability=[7,5],arch_list=["sm_75"],actual_device="cuda:0",autocast_fp16_verified=True,
        gradient_roster_matched=True,optimizer_updated=True,fp32_optimizer_moments_verified=True,cpu_fp32_reference_matched=True,guard_terminal_verified=False,
        training_corpus_used=False,trained_model_output=False,observed_fp16_modules=["duration","pitch","qkv","stop"],observed_sdpa_aten_operators=["aten::_scaled_dot_product_attention_math"],
        peak_allocated_bytes=1024,peak_reserved_bytes=2048,free_gpu_bytes_before=8065843200,gpu_memory_identity=dict(cuda_total_bytes=8164212736,device_properties_total_memory_bytes=8164212736,nvml_total_mib=8192,nvml_used_mib=94,nvml_free_mib=7693,uuid_match=True),scale_before=1024.,scale_after=1024.,cpu_reference_loss=.1,cuda_fp16_loss=.101,max_absolute_gradient_error=.0001)
    t=dict(status="verified-owned-fp16-smoke-terminal",scope_absent=True,cgroup_absent=True,global_swapout_delta=0,provisional_sha256="3"*64,prior_fp32_smoke_sha256="2"*64,
        manifest_sha=m.SM75_WHEEL_MANIFEST_SHA,exit_status=0,invocation_id="c"*32,unit="rtttl-v2-fp16-smoke-fixture.service")
    n=m.verify_fp16_smoke(native,s,t,"3"*64,"a"*40,"b"*40)
    for patch in (dict(cuda_total_bytes=0),dict(device_properties_total_memory_bytes=8*1024**3),dict(uuid_match=False),dict(nvml_total_mib=7800),dict(nvml_free_mib=6000),dict(nvml_used_mib=1025),dict(extra=True)):
        with pytest.raises(ValueError):m.verify_fp16_smoke(native,dict(s,gpu_memory_identity=dict(s["gpu_memory_identity"],**patch)),t,"3"*64,"a"*40,"b"*40)
    for bad in (dict(s,free_gpu_bytes_before=6*1024**3-1),dict(s,schema="rtttl-native-fp16-smoke-v1"),dict(s,gpu_memory_identity=None)):
        with pytest.raises(ValueError):m.verify_fp16_smoke(native,bad,t,"3"*64,"a"*40,"b"*40)
    assert n["fp16_verified"] is True
    for bad in (dict(s,actual_device="cpu"),dict(s,optimizer_updated=False),dict(s,scale_after=1),dict(s,peak_reserved_bytes=1024**3),dict(s,source_tree="f"*40)):
        with pytest.raises(ValueError):m.verify_fp16_smoke(native,bad,t,"3"*64,"a"*40,"b"*40)
    for bad in (dict(t,cgroup_absent=False),dict(t,exit_status=1),dict(t,prior_fp32_smoke_sha256="b"*64)):
        with pytest.raises(ValueError):m.verify_fp16_smoke(native,s,bad,"3"*64,"a"*40,"b"*40)

def test_total_families_not_training_families():
    r=plan(dict(independent_real_families=200,independent_real_training_families=99,checksums_sha256="c"*64),dict(fp32_verified=True,fp16_verified=True))
    assert all(j["status"]=="blocked" and j["blockers"]==["independent-eligible-family-threshold"] for j in r["jobs"])

def test_tensor_state_estimates_do_not_claim_measured_peak_or_admission():
    r=plan()
    for j in r["jobs"]:
        p=j["parameters"]
        assert j["checkpoint_tensor_state_estimate_bytes"]==12*p
        assert j["checkpoint_three_state_estimate_bytes"]==36*p
        assert j["bare_live_training_tensor_state_estimate_bytes"]==16*p
        assert j["activations_workspace_allocator_peak_bytes"] is None
        assert j["actual_peak_vram_bytes"] is None and j["actual_peak_host_bytes"] is None
        assert j["estimates_authorize_admission"] is False and j["measured_memory"] is False
        assert "conservative_parameter_state_estimate_bytes" not in j
