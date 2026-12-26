import json,subprocess,sys
from pathlib import Path
import pytest
import torch
from rtttl_gen.editor_native_fp16_smoke import fixture,cpu_reference,run_editor_native_fp16
from rtttl_gen.compound_editor import editor_loss
ROOT=Path(__file__).resolve().parents[1]
def test_editor_numeric_reference_exact_repeat_and_padding():
    torch.set_num_threads(1)
    m,b=fixture();a,grads=cpu_reference(m,b)
    n,c=fixture();v,other=cpu_reference(n,c)
    assert a==v and a>0 and grads.keys()==other.keys()
    assert int((~b["valid"]).sum())==1
    assert editor_loss(m,b)["targets"]==3
    for k in grads:torch.testing.assert_close(grads[k],other[k],atol=0,rtol=0)
    if torch.__version__!="2.13.0+cu126" or not torch.cuda.is_available():
        with pytest.raises(RuntimeError):run_editor_native_fp16(source_commit="a"*40,source_tree="b"*40)
def test_editor_native_plan_and_cpu_refusal():
    cmd=[sys.executable,"-B",str(ROOT/"scripts/verify_editor_native_fp16.py")]
    r=subprocess.run(cmd+["--plan"],capture_output=True,text=True,check=True);p=json.loads(r.stdout)
    assert p["arm"]=="H" and not p["actual_dispatch"] and p["prior_native_proofs_required"]
    if not torch.cuda.is_available():
        r=subprocess.run(cmd+["--execute"],capture_output=True,text=True)
        # Tracked source must be clean before execution; actual native refusal
        # tested after commit, but dirty source is also fail-closed.
        assert r.returncode!=0

def test_editor_separate_terminal_and_prior_native_proofs():
    from rtttl_gen.editor_smoke_receipt import verify_editor_smoke
    native=dict(fp32_verified=True,fp16_verified=True,smoke_sha256="1"*64,fp16_smoke_sha256="2"*64)
    s=dict(schema="rtttl-editor-native-fp16-smoke-v2",status="verified-editor-cuda-fp16-autocast-scaler",source_commit="a"*40,source_tree="b"*40,
           torch="2.13.0+cu126",cuda="12.6",compute_capability=[7,5],arch_list=["sm_75"],actual_device="cuda:0",
           bidirectional_editor=True,key_padding_fixture=True,autocast_fp16_verified=True,gradient_roster_matched=True,optimizer_updated=True,fp32_optimizer_moments_verified=True,cpu_fp32_reference_matched=True,
           actual_cuda_kernel_timing=False,guard_terminal_verified=False,training_corpus_used=False,trained_model_output=False,selected_pitch_targets=3,observed_fp16_modules=["ff1","ff2","pitch"],observed_sdpa_aten_operators=["aten::_scaled_dot_product_attention_math"],
           scale_before=1024.,scale_after=1024.,cpu_reference_loss=.1,cuda_fp16_loss=.101,max_absolute_gradient_error=.001,loss_tolerance={"atol":.015,"rtol":.01},gradient_tolerance={"atol":.002,"rtol":.05},peak_allocated_bytes=1024,peak_reserved_bytes=2048,free_gpu_bytes_before=8065843200,gpu_memory_identity=dict(cuda_total_bytes=8164212736,device_properties_total_memory_bytes=8164212736,nvml_total_mib=8192,nvml_used_mib=94,nvml_free_mib=7693,uuid_match=True))
    t=dict(status="verified-owned-editor-fp16-smoke-terminal",provisional_sha256="3"*64,scope_absent=True,cgroup_absent=True,watchdog_breach=False,global_swapout_delta=0,exit_status=0,prior_fp32_smoke_sha256="1"*64,prior_causal_fp16_smoke_sha256="2"*64,manifest_sha="4"*64,unit="rtttl-v2-editor-fp16-smoke-fixture.service",invocation_id="a"*32)
    def run(n=native,s=s,t=t):
        return verify_editor_smoke(n,s,t,smoke_sha="3"*64,source_commit="a"*40,source_tree="b"*40,wheel_manifest_sha="4"*64)
    assert run()["editor_fp16_verified"] and not run()["launch_authorized"]
    for patch in (dict(uuid_match=False),dict(cuda_total_bytes=0),dict(nvml_total_mib=7800),dict(device_properties_total_memory_bytes=8*1024**3)):
        with pytest.raises(ValueError):run(s=dict(s,gpu_memory_identity=dict(s["gpu_memory_identity"],**patch)))
    with pytest.raises(ValueError):run(s=dict(s,schema="rtttl-editor-native-fp16-smoke-v1"))
    with pytest.raises(ValueError):run(s=dict(s,free_gpu_bytes_before=6*1024**3-1))
    for n,s2,t2 in ((dict(native,fp16_verified=False),s,t),(native,dict(s,key_padding_fixture=False),t),(native,dict(s,observed_fp16_modules=["qkv","stop"]),t),(native,s,dict(t,global_swapout_delta=1)),(native,s,dict(t,prior_causal_fp16_smoke_sha256="5"*64)),(native,s,dict(t,scope_absent=False))):
        with pytest.raises(ValueError):run(n,s2,t2)
