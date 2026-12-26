#!/usr/bin/env python3
"""Prepare exact private Athena job argv and prerequisite checks. Never dispatch."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from rtttl_gen.evaluation_protocol import clean_source_commit,sha_file,SHA

JOBS=(("C","train_v1_release.py","v1_release_job_2m.json",2009472),
      ("D","train_compound.py","compound_job_2m.json",1970943),
      ("E","train_compound.py","compound_job_5m.json",5026623),
      ("F","train_compound.py","compound_job_15m.json",14726079))
SM75_TORCH="2.13.0+cu126"
SM75_WHEEL_MANIFEST_SHA="497f0f8450b1a4c716b14da9732f34e36d9600955a86df3091e3f57387473817"
MIN_DISK_FREE=2*1024**3
HOST_RESERVE=2*1024**3
GPU_RESERVE=1*1024**3

def exact_json(path,expected,max_bytes=64*1024*1024):
    if not path or not isinstance(expected,str) or not SHA.fullmatch(expected):raise ValueError("Missing exact reviewed receipt")
    path=Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size>max_bytes or sha_file(path)!=expected:
        raise ValueError("Receipt unavailable or hash mismatch")
    return json.loads(path.read_text())

def corpus_metadata(root,pin):
    """Plan checks metadata only; trainer rechecks actual train+val before work."""
    root=Path(root)
    checks=exact_json(root/"checksums.json",pin)
    stats=exact_json(root/"stats.json",checks.get("stats.json"))
    if stats.get("schema")!="rtttl-v2-release-dataset-v1" or stats.get("fixture_only") is not False or stats.get("release_dataset_eligible") is not True or stats.get("leakage_checks_passed") is not True:
        raise ValueError("Corpus not eligible for release-model training")
    n=stats.get("independent_real_families")
    if type(n) is not int or n<3:raise ValueError("Insufficient independent family proof")
    from rtttl_gen.family_gate import real_training_family_count
    manifest_path=root/"manifest.jsonl"
    if manifest_path.is_symlink() or not manifest_path.is_file() or manifest_path.stat().st_size>64*1024*1024 or not isinstance(checks.get("manifest.jsonl"),str) or not SHA.fullmatch(checks["manifest.jsonl"]) or sha_file(manifest_path)!=checks["manifest.jsonl"]:
        raise ValueError("Exact retained family manifest required")
    with manifest_path.open(encoding="utf8") as f:
        train_families=real_training_family_count((json.loads(line) for line in f if line.strip()),stats)
    return dict(checksums_sha256=pin,stats_sha256=checks["stats.json"],independent_real_families=n,independent_real_training_families=train_families,
                train_sha256=checks.get("train.jsonl"),val_sha256=checks.get("val.jsonl"),train_counts=stats.get("split_counts",{}).get("train",{}))

def verify_fp32_smoke(smoke,terminal,smoke_sha):
    """Existing native smoke receipt plus independent operator terminal.
    Metadata validation only, not a host-current safety permission.
    """
    if not isinstance(smoke,dict) or not isinstance(terminal,dict):raise ValueError("CUDA smoke or terminal evidence missing")
    if (smoke.get("status")!="verified-cuda-fp32-optimizer" or smoke.get("torch")!=SM75_TORCH or smoke.get("cuda")!="12.6"
        or smoke.get("compute_capability")!=[7,5] or "sm_75" not in smoke.get("arch_list",[])
        or smoke.get("optimizer_updated") is not True or smoke.get("cpu_fp32_reference_matched") is not True
        or smoke.get("global_swapout_delta")!=0 or smoke.get("final_gpu_compute_processes")!=0
        or type(smoke.get("loss")) not in (int,float) or not math.isfinite(smoke["loss"])
        or smoke.get("manifest_sha")!=SM75_WHEEL_MANIFEST_SHA
        or type(smoke.get("peak_allocated_bytes")) is not int or type(smoke.get("peak_reserved_bytes")) is not int
        or not 0<smoke["peak_allocated_bytes"]<=smoke["peak_reserved_bytes"]):
        raise ValueError("Native CUDA FP32 proof not verified")
    if (terminal.get("status")!="verified-owned-smoke-terminal" or terminal.get("scope_absent") is not True
        or terminal.get("cgroup_absent") is not True or terminal.get("global_swapout_delta")!=0 or terminal.get("provisional_sha256")!=smoke_sha
        or type(terminal.get("exit_status")) is not int or terminal["exit_status"]!=0
        or not isinstance(terminal.get("invocation_id"),str) or not re.fullmatch(r"[a-f0-9]{32}",terminal["invocation_id"])
        or not isinstance(terminal.get("unit"),str) or not re.fullmatch(r"rtttl-v2-bootstrap-smoke-[a-z0-9-]+\.service",terminal["unit"])):
        raise ValueError("Independent native smoke cleanup receipt missing")
    return dict(torch=SM75_TORCH,cuda="12.6",compute_capability=[7,5],fp32_verified=True,fp16_verified=False,smoke_sha256=smoke_sha)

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

def verify_fp16_smoke(native,smoke,terminal,smoke_sha,source_commit,source_tree):
    """Separate native FP16 receipt and operator terminal; no execution."""
    if not native or native.get("fp32_verified") is not True:
        raise ValueError("Prior native FP32 smoke required")
    if (not isinstance(smoke,dict) or smoke.get("schema")!="rtttl-native-fp16-smoke-v2"
        or smoke.get("status")!="verified-cuda-fp16-autocast-scaler" or smoke.get("source_commit")!=source_commit
        or smoke.get("source_tree")!=source_tree or smoke.get("torch")!=SM75_TORCH or smoke.get("cuda")!="12.6"
        or smoke.get("compute_capability")!=[7,5] or "sm_75" not in smoke.get("arch_list",[])
        or smoke.get("actual_device")!="cuda:0" or any(smoke.get(k) is not True for k in
             ("autocast_fp16_verified","gradient_roster_matched","optimizer_updated","fp32_optimizer_moments_verified","cpu_fp32_reference_matched"))
        or smoke.get("guard_terminal_verified") is not False or smoke.get("training_corpus_used") is not False or smoke.get("trained_model_output") is not False
        or smoke.get("observed_fp16_modules")!=["duration","pitch","qkv","stop"]
        or not isinstance(smoke.get("observed_sdpa_aten_operators"),list) or not smoke["observed_sdpa_aten_operators"]
        or not all(isinstance(x,str) and "_scaled_dot_product" in x for x in smoke["observed_sdpa_aten_operators"])
        or type(smoke.get("peak_allocated_bytes")) is not int or type(smoke.get("peak_reserved_bytes")) is not int
        or not 0<smoke["peak_allocated_bytes"]<=min(smoke["peak_reserved_bytes"],256*1024**2) or smoke["peak_reserved_bytes"]>512*1024**2
        or not verified_gpu_memory_identity(smoke)
        or any(type(smoke.get(k)) not in (int,float) or not math.isfinite(smoke[k]) for k in ("scale_before","scale_after","cpu_reference_loss","cuda_fp16_loss","max_absolute_gradient_error"))
        or smoke["scale_before"]<=0 or smoke["scale_after"]<smoke["scale_before"] or not math.isclose(smoke["cpu_reference_loss"],smoke["cuda_fp16_loss"],abs_tol=.015,rel_tol=.01)):
        raise ValueError("Native FP16 proof unavailable")
    if (not isinstance(terminal,dict) or terminal.get("status")!="verified-owned-fp16-smoke-terminal" or terminal.get("scope_absent") is not True
        or terminal.get("cgroup_absent") is not True or terminal.get("global_swapout_delta")!=0 or terminal.get("provisional_sha256")!=smoke_sha
        or terminal.get("prior_fp32_smoke_sha256")!=native["smoke_sha256"] or terminal.get("manifest_sha")!=SM75_WHEEL_MANIFEST_SHA
        or type(terminal.get("exit_status")) is not int or terminal["exit_status"]!=0
        or not isinstance(terminal.get("invocation_id"),str) or not re.fullmatch(r"[a-f0-9]{32}",terminal["invocation_id"])
        or not isinstance(terminal.get("unit"),str) or not re.fullmatch(r"rtttl-v2-fp16-smoke-[a-z0-9-]+\.service",terminal["unit"])):
        raise ValueError("Independent FP16 terminal proof unavailable")
    return {**native,"fp16_verified":True,"fp16_smoke_sha256":smoke_sha}

def plan(*,source_commit,source_tree,source_root,python_path,private_root,data_root,corpus=None,native=None):
    """Always plan-only. No process invocation or safety admission."""
    if not re.fullmatch(r"[a-f0-9]{40}",source_commit) or not re.fullmatch(r"[a-f0-9]{40}",source_tree):raise ValueError("Exact source commit/tree required")
    for value in (source_root,python_path,private_root,data_root):
        if not isinstance(value,str) or not Path(value).is_absolute() or "\n" in value or "\x00" in value:raise ValueError("Explicit native absolute paths")
    jobs=[]
    for arm,script,config,params in JOBS:
        config_path=ROOT/"configs"/config
        c=json.loads(config_path.read_text())
        blockers=[]
        if not corpus or corpus.get("independent_real_training_families",0)<c["minimum_real_families"]:blockers.append("independent-eligible-family-threshold")
        if not native or native.get("fp32_verified") is not True:blockers.append("native-cuda-fp32-smoke")
        if c["training"]["precision"]=="fp16" and (not native or native.get("fp16_verified") is not True):blockers.append("separate-native-fp16-autocast-scaler-proof")
        run=str(Path(private_root)/("pilot-"+arm))
        job=dict(arm=arm,config=config,config_sha256=sha_file(config_path),parameters=params,
            precision=c["training"]["precision"],pilot_updates=200,full_schedule_preserved=True,
            min_real_families=c["minimum_real_families"],minimum_real_training_families=c["minimum_real_families"],run=run,blockers=blockers,status="blocked" if blockers else "ready-for-independent-native-review",
            checkpoint_tensor_state_estimate_bytes=params*12,checkpoint_three_state_estimate_bytes=params*12*3,
            bare_live_training_tensor_state_estimate_bytes=params*16,
            activations_workspace_allocator_peak_bytes=None,actual_peak_vram_bytes=None,actual_peak_host_bytes=None,
            estimates_authorize_admission=False,measured_memory=False,actual_launch=False)
        if not blockers:
            job["proposed_argv"]=[python_path,str(Path(source_root)/"scripts"/script),"--config",str(Path(source_root)/"configs"/config),"--execute",
                "--data",data_root,"--checksums-sha256",corpus["checksums_sha256"],"--run",run,"--stop-after-steps","200"]
        jobs.append(job)
    return dict(schema="rtttl-athena-private-job-plan-v1",status="plan-only",source_commit=source_commit,source_tree=source_tree,
        corpus_metadata=corpus,native_smoke_metadata=native,jobs=jobs,parallel_gpu_jobs=1,actual_dispatch=False,launch_authorized=False,
        required_fresh_external_preflight=dict(min_disk_reserve_bytes=MIN_DISK_FREE,host_reserve_bytes=HOST_RESERVE,gpu_reserve_bytes=GPU_RESERVE,
            no_global_swapout=True,no_competing_compute=True,confirmed_owned_process_cleanup=True,watchdog_and_exclusive_lock=True),
        next_stage="After each actual measured pilot, review allocated/reserved/device usage, host RSS, temperature, step loss/skips and throughput; changes to batch/accumulation need separate reviewed config. No automatic hardware permission from this plan.")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",action="store_true",required=True)
    p.add_argument("--source-root",required=True);p.add_argument("--python",required=True);p.add_argument("--private-root",required=True);p.add_argument("--data-root",required=True)
    p.add_argument("--corpus-checksums-sha");p.add_argument("--smoke",type=Path);p.add_argument("--smoke-sha");p.add_argument("--smoke-terminal",type=Path);p.add_argument("--smoke-terminal-sha")
    p.add_argument("--fp16-smoke",type=Path);p.add_argument("--fp16-smoke-sha");p.add_argument("--fp16-terminal",type=Path);p.add_argument("--fp16-terminal-sha")
    a=p.parse_args()
    commit=clean_source_commit(ROOT);tree=subprocess.check_output(["git","rev-parse","HEAD^{tree}"],cwd=ROOT,text=True).strip()
    corpus=native=None;reasons=[]
    if a.corpus_checksums_sha:
        try:corpus=corpus_metadata(a.data_root,a.corpus_checksums_sha)
        except (ValueError,OSError,TypeError):reasons.append("exact-release-corpus-metadata-unavailable")
    if a.smoke or a.smoke_terminal:
        try:native=verify_fp32_smoke(exact_json(a.smoke,a.smoke_sha),exact_json(a.smoke_terminal,a.smoke_terminal_sha),a.smoke_sha)
        except (ValueError,OSError,TypeError):reasons.append("exact-native-smoke-terminal-unavailable")
    if a.fp16_smoke or a.fp16_terminal:
        try:native=verify_fp16_smoke(native,exact_json(a.fp16_smoke,a.fp16_smoke_sha),exact_json(a.fp16_terminal,a.fp16_terminal_sha),a.fp16_smoke_sha,commit,tree)
        except (ValueError,OSError,TypeError):reasons.append("exact-native-fp16-terminal-unavailable")
    result=plan(source_commit=commit,source_tree=tree,source_root=a.source_root,python_path=a.python,private_root=a.private_root,data_root=a.data_root,corpus=corpus,native=native)
    result["metadata_refusals"]=reasons;print(json.dumps(result,indent=2))
if __name__=="__main__":main()
