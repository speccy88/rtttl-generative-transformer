"""Tiny numeric native FP16 proof, not model training or hardware admission.

Execution requires explicit reviewed CUDA environment and an independent
external watchdog/terminal cleanup receipt. No model files, data, tokenizer
inputs from external sources, inference/generation or network access.
"""
from __future__ import annotations
import copy
import math
import re
import subprocess
import torch
from .compound_model import CompoundTransformer,compound_loss

SCHEMA="rtttl-native-fp16-smoke-v2"
TORCH="2.13.0+cu126"
CUDA="12.6"
LOSS_ATOL=.015
LOSS_RTOL=.01
GRAD_ATOL=.002
GRAD_RTOL=.05
MAX_ALLOCATED=256*1024**2
MAX_RESERVED=512*1024**2
MIN_FREE=6*1024**3

def fixture():
    """Original numeric tensor IDs, no music sequence returned or rendered."""
    torch.manual_seed(20261226)
    model=CompoundTransformer(context_events=4,d_model=16,n_layers=1,n_heads=2,dropout=0)
    batch=dict(events=torch.tensor([[[49,97,12,33],[2,95,3,32],[48,96,1,32]],
                                    [[49,97,12,33],[7,95,4,32],[11,51,2,32]]],dtype=torch.long),
        tempo=torch.tensor([[0.],[.25]],dtype=torch.float32),conditions=torch.tensor([[12,2,0,0],[0,0,0,0]],dtype=torch.long),
        target_stop=torch.tensor([[0,0,1],[0,0,1]],dtype=torch.long),
        target_pitch=torch.tensor([[2,48,-100],[7,11,-100]],dtype=torch.long),
        target_duration=torch.tensor([[3,1,-100],[4,2,-100]],dtype=torch.long))
    return model,batch

def cpu_reference(model,batch):
    """FP32 numeric reference only; not possible native smoke substitution."""
    ref=copy.deepcopy(model).cpu().train()
    inputs={k:v.cpu() for k,v in batch.items()}
    r=compound_loss(ref,inputs)
    r["loss"].backward()
    grads={k:p.grad.detach().clone() for k,p in ref.named_parameters() if p.grad is not None}
    if not grads or not math.isfinite(float(r["loss"].detach())) or not all(bool(torch.isfinite(g).all()) for g in grads.values()):
        raise ValueError("Nonfinite CPU numerical reference")
    return float(r["loss"].detach()),grads

def cuda_memory_identity(gpu):
    """Distinguish physical GPU capacity from CUDA's usable memory.

    The independent external watchdog still checks the physical board and
    its unchanged host/GPU limits. Check actual same-device native values
    immediately before allocating the tiny fixture.
    """
    free,total=torch.cuda.mem_get_info()
    props=torch.cuda.get_device_properties(gpu)
    prop_total=props.total_memory
    if (type(free) is not int or type(total) is not int or type(prop_total) is not int
            or not MIN_FREE<=free<=total or total!=prop_total or not 0<total<=8*1024**3):
        raise RuntimeError("Insufficient actual CUDA free-memory proof")
    try:
        raw=subprocess.check_output(
            ["/usr/bin/nvidia-smi","--query-gpu=uuid,compute_cap,memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],timeout=1,text=True,stderr=subprocess.DEVNULL)
        rows=raw.strip().splitlines()
        if len(rows)!=1:raise ValueError()
        fields=[x.strip() for x in rows[0].split(",")]
        if len(fields)!=5 or fields[1]!="7.5":raise ValueError()
        physical,used,nv_free=map(int,fields[2:])
        if physical!=8192 or not 0<=used<=1024 or not 6144<=nv_free<=8192:raise ValueError()
        def normalize(v):
            if isinstance(v,bytes) and len(v)==16:return v.hex()
            result=str(v).lower().removeprefix("gpu-").replace("-","")
            if not re.fullmatch(r"[a-f0-9]{32}",result):raise ValueError()
            return result
        nv_uuid=normalize(fields[0])
        uuid=getattr(props,"uuid",None)
        uuid_match=None if uuid is None else normalize(uuid)==nv_uuid
        if uuid_match is False:raise ValueError()
    except (OSError,subprocess.SubprocessError,ValueError,TypeError):
        raise RuntimeError("Native CUDA physical identity not verified") from None
    return dict(cuda_total_bytes=total,device_properties_total_memory_bytes=prop_total,
                nvml_total_mib=physical,nvml_used_mib=used,nvml_free_mib=nv_free,
                uuid_match=uuid_match),free

def run_native_fp16(*,source_commit,source_tree):
    if torch.__version__!=TORCH or torch.version.cuda!=CUDA:
        raise RuntimeError("Exact approved native CUDA torch build required")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_capability(0)!=(7,5) or "sm_75" not in torch.cuda.get_arch_list():
        raise RuntimeError("Actual reviewed single SM75 CUDA unavailable; no CPU fallback")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.cuda.manual_seed_all(20261226)
    gpu=torch.device("cuda:0")
    memory_identity,free=cuda_memory_identity(gpu)
    torch.cuda.reset_peak_memory_stats(gpu)
    model,batch=fixture();reference_loss,reference_grads=cpu_reference(model,batch)
    model=model.to(gpu).train();batch={k:v.to(gpu) for k,v in batch.items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,foreach=False,fused=False)
    scaler=torch.amp.GradScaler("cuda",enabled=True,init_scale=1024.,growth_interval=2000)
    if not scaler.is_enabled():raise RuntimeError("Native GradScaler unavailable")
    initial=[p.detach().clone() for p in model.parameters()]
    dtype_seen={}
    hooks=[]
    def capture(name):
        def observe(module,args,out):
            dtype_seen[name]=(str(out.dtype),out.device.type)
        return observe
    for name,module in (("qkv",model.blocks[0].attention.qkv),("stop",model.stop_head),("pitch",model.pitch_head),("duration",model.duration_head[-1])):
        hooks.append(module.register_forward_hook(capture(name)))
    try:
        # CPU profiler sees actual selected SDPA ATen operator; no speculative
        # flash/memory-efficient claim or GPU kernel timing. Use supported
        # default path just like production model, without forcing a backend.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=True):
                r=compound_loss(model,batch)
            loss=r["loss"]
            if loss.device.type!="cuda" or not bool(torch.isfinite(loss)) or loss.dtype!=torch.float32:
                raise RuntimeError("Native FP32 loss on CUDA not verified")
            scale_before=float(scaler.get_scale())
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
        if set(dtype_seen)!={"qkv","stop","pitch","duration"} or any(v!=("torch.float16","cuda") for v in dtype_seen.values()):
            raise RuntimeError("Actual native autocast FP16 operation proof missing")
        measured_loss=float(loss.detach())
        if not math.isclose(measured_loss,reference_loss,abs_tol=LOSS_ATOL,rel_tol=LOSS_RTOL):
            raise RuntimeError("FP16 loss does not match FP32 numerical reference")
        max_grad_error=0.;observed=0
        for name,p in model.named_parameters():
            if name not in reference_grads:
                if p.grad is not None:raise RuntimeError("Unexpected gradient roster")
                continue
            if p.grad is None or p.grad.dtype!=torch.float32 or p.grad.device.type!="cuda" or not bool(torch.isfinite(p.grad).all()):
                raise RuntimeError("Missing/nonfinite/non-native FP32 gradient")
            actual=p.grad.detach().cpu();ref=reference_grads[name]
            if not torch.allclose(actual,ref,atol=GRAD_ATOL,rtol=GRAD_RTOL):
                raise RuntimeError("FP16 gradient does not match FP32 numerical reference")
            max_grad_error=max(max_grad_error,float((actual-ref).abs().max()));observed+=1
        if observed!=len(reference_grads):raise RuntimeError("Gradient roster mismatch")
        scaler.step(optimizer);scaler.update();torch.cuda.synchronize(gpu)
        scale_after=float(scaler.get_scale())
        if scale_after<scale_before or not any(not torch.equal(a,p) for a,p in zip(initial,model.parameters())):
            raise RuntimeError("Scaler optimizer update skipped")
        if not all(p.dtype==torch.float32 and p.device.type=="cuda" and bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise RuntimeError("Invalid FP32 parameter state")
        if len(optimizer.state)!=len(reference_grads) or any(not all(s[k].dtype==torch.float32 and s[k].device.type=="cuda" and bool(torch.isfinite(s[k]).all()) for k in ("exp_avg","exp_avg_sq")) for s in optimizer.state.values()):
            raise RuntimeError("Missing/non-native FP32 optimizer moments")
        alloc=torch.cuda.max_memory_allocated(gpu);reserved=torch.cuda.max_memory_reserved(gpu)
        if not 0<alloc<=MAX_ALLOCATED or not alloc<=reserved<=MAX_RESERVED:
            raise RuntimeError("Tiny smoke memory bound exceeded")
        # Known ATen operator keys identify selected implementation family,
        # not a vendor kernel speed/availability claim.
        operators=sorted({x.key for x in prof.key_averages() if "_scaled_dot_product" in x.key})
        if not operators:raise RuntimeError("SDPA backend operation not observed")
        return dict(schema=SCHEMA,status="verified-cuda-fp16-autocast-scaler",source_commit=source_commit,source_tree=source_tree,
            torch=torch.__version__,cuda=torch.version.cuda,compute_capability=[7,5],arch_list=torch.cuda.get_arch_list(),
            actual_device="cuda:0",autocast_fp16_verified=True,gradient_roster_matched=True,optimizer_updated=True,
            fp32_optimizer_moments_verified=True,cpu_fp32_reference_matched=True,scale_before=scale_before,scale_after=scale_after,
            cpu_reference_loss=reference_loss,cuda_fp16_loss=measured_loss,max_absolute_gradient_error=max_grad_error,
            loss_tolerance=dict(atol=LOSS_ATOL,rtol=LOSS_RTOL),gradient_tolerance=dict(atol=GRAD_ATOL,rtol=GRAD_RTOL),
            observed_sdpa_aten_operators=operators,actual_cuda_kernel_timing=False,observed_fp16_modules=sorted(dtype_seen),
            peak_allocated_bytes=alloc,peak_reserved_bytes=reserved,free_gpu_bytes_before=free,gpu_memory_identity=memory_identity,
            guard_terminal_verified=False,training_corpus_used=False,trained_model_output=False)
    finally:
        for h in hooks:h.remove()
