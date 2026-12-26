"""Metadata-only independent terminal gate for H; never grants launch permission."""
import math
import re
from .evaluation_protocol import SHA

def verified_gpu_memory_identity(smoke):
    identity=smoke.get("gpu_memory_identity")
    free=smoke.get("free_gpu_bytes_before")
    if not isinstance(identity,dict) or set(identity)!={"cuda_total_bytes","device_properties_total_memory_bytes","nvml_total_mib","nvml_used_mib","nvml_free_mib","uuid_match"}:
        return False
    total=identity["cuda_total_bytes"]
    props=identity["device_properties_total_memory_bytes"]
    return (type(free) is int and type(total) is int and type(props) is int
            and 6*1024**3<=free<=total==props<=8*1024**3
            and all(type(identity[k]) is int for k in ("nvml_total_mib","nvml_used_mib","nvml_free_mib"))
            and identity["nvml_total_mib"]==8192 and 0<=identity["nvml_used_mib"]<=1024
            and 6144<=identity["nvml_free_mib"]<=8192
            and (identity["uuid_match"] is True or identity["uuid_match"] is None))

def verify_editor_smoke(native,smoke,terminal,*,smoke_sha,source_commit,source_tree,wheel_manifest_sha):
    if not isinstance(native,dict) or native.get("fp32_verified") is not True or native.get("fp16_verified") is not True or not all(isinstance(native.get(k),str) and SHA.fullmatch(native[k]) for k in ("smoke_sha256","fp16_smoke_sha256")):
        raise ValueError("Prior separately verified native FP32 and causal FP16 proofs required")
    if not isinstance(smoke_sha,str) or not SHA.fullmatch(smoke_sha) or not isinstance(smoke,dict) or smoke.get("schema")!="rtttl-editor-native-fp16-smoke-v2" or smoke.get("status")!="verified-editor-cuda-fp16-autocast-scaler" or smoke.get("source_commit")!=source_commit or smoke.get("source_tree")!=source_tree:
        raise ValueError("Exact editor native smoke source identity missing")
    if smoke.get("torch")!="2.13.0+cu126" or smoke.get("cuda")!="12.6" or smoke.get("compute_capability")!=[7,5] or "sm_75" not in smoke.get("arch_list",[]) or smoke.get("actual_device")!="cuda:0":
        raise ValueError("Actual native editor device unavailable")
    if any(smoke.get(k) is not True for k in ("bidirectional_editor","key_padding_fixture","autocast_fp16_verified","gradient_roster_matched","optimizer_updated","fp32_optimizer_moments_verified","cpu_fp32_reference_matched")) or any(smoke.get(k) is not False for k in ("actual_cuda_kernel_timing","guard_terminal_verified","training_corpus_used","trained_model_output")) or type(smoke.get("selected_pitch_targets")) is not int or smoke["selected_pitch_targets"]!=3 or smoke.get("observed_fp16_modules")!=["ff1","ff2","pitch"]:
        raise ValueError("Exact editor numeric path proof missing")
    operators=smoke.get("observed_sdpa_aten_operators")
    if not isinstance(operators,list) or not operators or not all(isinstance(x,str) and "_scaled_dot_product" in x for x in operators):raise ValueError("No observed editor SDPA operation")
    for k in ("scale_before","scale_after","cpu_reference_loss","cuda_fp16_loss","max_absolute_gradient_error"):
        if type(smoke.get(k)) not in (float,int) or not math.isfinite(smoke[k]) or smoke[k]<0:raise ValueError("Nonfinite editor proof")
    if smoke["scale_before"]<=0 or smoke["scale_after"]<smoke["scale_before"] or not math.isclose(smoke["cuda_fp16_loss"],smoke["cpu_reference_loss"],abs_tol=.015,rel_tol=.01) or smoke.get("loss_tolerance")!={"atol":.015,"rtol":.01} or smoke.get("gradient_tolerance")!={"atol":.002,"rtol":.05}:
        raise ValueError("Editor loss/scaler/tolerance mismatch")
    if any(type(smoke.get(k)) is not int for k in ("peak_allocated_bytes","peak_reserved_bytes","free_gpu_bytes_before")) or not 0<smoke["peak_allocated_bytes"]<=min(256*1024**2,smoke["peak_reserved_bytes"]) or smoke["peak_reserved_bytes"]>512*1024**2 or not verified_gpu_memory_identity(smoke):
        raise ValueError("Editor tiny memory bound unavailable")
    if (not isinstance(terminal,dict) or terminal.get("status")!="verified-owned-editor-fp16-smoke-terminal" or terminal.get("provisional_sha256")!=smoke_sha or terminal.get("scope_absent") is not True or terminal.get("cgroup_absent") is not True or terminal.get("watchdog_breach") is not False or type(terminal.get("global_swapout_delta")) is not int or terminal["global_swapout_delta"]!=0 or type(terminal.get("exit_status")) is not int or terminal["exit_status"]!=0 or terminal.get("prior_fp32_smoke_sha256")!=native["smoke_sha256"] or terminal.get("prior_causal_fp16_smoke_sha256")!=native["fp16_smoke_sha256"] or terminal.get("manifest_sha")!=wheel_manifest_sha or not isinstance(terminal.get("unit"),str) or not re.fullmatch(r"rtttl-v2-editor-fp16-smoke-[a-z0-9-]+\.service",terminal["unit"]) or not isinstance(terminal.get("invocation_id"),str) or not re.fullmatch(r"[a-f0-9]{32}",terminal["invocation_id"])):
        raise ValueError("Independent editor native terminal missing")
    return dict(editor_fp16_verified=True,editor_fp16_smoke_sha256=smoke_sha,launch_authorized=False,full_editor_memory_measured=False)
