"""Explicit experimental V2 ONNX ABI and parity verifier, not release authority."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from .compound_tokenizer import CompoundTokenizer,BOS
from .evaluation_protocol import sha_file

ABI="rtttl-compound-graph-v2.0"
OPSET=17
FP32_ATOL=2e-5
FP32_RTOL=2e-4
CORE_FILE="causal-state.onnx"
DURATION_FILE="conditional-duration.onnx"

class CausalGraph(nn.Module):
    def __init__(self,model):
        super().__init__();self.model=model
    def forward(self,events,tempo,conditions):
        out=self.model(events,tempo,conditions)
        return out["stop_logits"],out["pitch_logits"],out["states"]

class DurationGraph(nn.Module):
    def __init__(self,model):
        super().__init__();self.chosen_pitch=model.chosen_pitch;self.duration_head=model.duration_head
    def forward(self,states,selected_pitch):
        return self.duration_head(states+self.chosen_pitch(selected_pitch))

def contract(model):
    d=model.config["d_model"]
    return dict(schema=ABI,precision="float32",opset=OPSET,context_events=model.context_events,
        d_model=d,tokenizer=CompoundTokenizer().to_dict(),
        core=dict(file=CORE_FILE,inputs=[dict(name="events",dtype="int64",shape=["batch","events",4]),
                     dict(name="tempo",dtype="float32",shape=["batch",1]),
                     dict(name="conditions",dtype="int64",shape=["batch",4])],
                  outputs=[dict(name="stop_logits",dtype="float32",shape=["batch","events",2]),
                     dict(name="pitch_logits",dtype="float32",shape=["batch","events",49]),
                     dict(name="states",dtype="float32",shape=["batch","events",d])]),
        duration=dict(file=DURATION_FILE,inputs=[dict(name="states",dtype="float32",shape=["batch","events",d]),
                     dict(name="selected_pitch",dtype="int64",shape=["batch","events"])],
                  outputs=[dict(name="duration_logits",dtype="float32",shape=["batch","events",12])]),
        constraints=dict(batch_min=1,event_min=1,event_max=model.context_events,selected_pitch_min=0,selected_pitch_max=48),
        parity_tolerance=dict(atol=FP32_ATOL,rtol=FP32_RTOL),
        cache_layout="none; complete reference causal window, no claimed incremental KV cache")

def fixture_inputs(batch,length,width):
    # Numeric valid-range tensors only; not a melody-generation test.
    g=torch.Generator().manual_seed(20261226+batch*13+length)
    events=torch.stack([torch.randint(0,49,(batch,length),generator=g),
        torch.randint(0,95,(batch,length),generator=g),
        torch.randint(0,12,(batch,length),generator=g),
        torch.full((batch,length),32,dtype=torch.long)],-1)
    events[:,0]=torch.tensor(BOS)
    tempo=torch.linspace(-.5,.5,batch).reshape(batch,1).float()
    conditions=torch.tensor([12,2,0,0]).expand(batch,4).clone()
    if batch>1:conditions[1]=torch.tensor([3,1,4,3])
    chosen=torch.randint(0,49,(batch,length),generator=g,dtype=torch.long)
    return events,tempo,conditions,chosen

def export_graphs(model,output):
    """Export in-memory initialized/verified model to new private directory.
    No artifact discovery, checkpoint loading, upload, or publication.
    """
    import onnx
    output=Path(output)
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    if any(p.device.type!="cpu" or p.dtype!=torch.float32 for p in model.parameters()):
        raise ValueError("Only explicit CPU FP32 reference export supported")
    model.eval()
    core=CausalGraph(model).eval();duration=DurationGraph(model).eval()
    events,tempo,conditions,chosen=fixture_inputs(1,min(3,model.context_events),model.config["d_model"])
    with torch.no_grad():
        _,_,states=core(events,tempo,conditions)
        torch.onnx.export(core,(events,tempo,conditions),str(output/CORE_FILE),input_names=["events","tempo","conditions"],
            output_names=["stop_logits","pitch_logits","states"],dynamic_axes={"events":{0:"batch",1:"events"},
                "tempo":{0:"batch"},"conditions":{0:"batch"},"stop_logits":{0:"batch",1:"events"},
                "pitch_logits":{0:"batch",1:"events"},"states":{0:"batch",1:"events"}},
            opset_version=OPSET,dynamo=False)
        torch.onnx.export(duration,(states,chosen),str(output/DURATION_FILE),input_names=["states","selected_pitch"],
            output_names=["duration_logits"],dynamic_axes={"states":{0:"batch",1:"events"},"selected_pitch":{0:"batch",1:"events"},
                "duration_logits":{0:"batch",1:"events"}},opset_version=OPSET,dynamo=False)
    for f in (CORE_FILE,DURATION_FILE):
        graph=onnx.load(output/f,load_external_data=False)
        if any(x.data_location==onnx.TensorProto.EXTERNAL for x in graph.graph.initializer):
            raise ValueError("Unexpected external data artifact")
        onnx.checker.check_model(graph,full_check=True)
    return contract(model)

def _check_session(session,definition):
    # Dynamic named batch/events explicitly required, exact fixed feature widths.
    def check(actual,declared):
        if len(actual)!=len(declared):raise ValueError("ONNX tensor roster differs")
        for a,d in zip(actual,declared):
            dtype={"int64":"tensor(int64)","float32":"tensor(float)"}[d["dtype"]]
            if a.name!=d["name"] or a.type!=dtype or a.shape!=d["shape"]:
                raise ValueError(f"ONNX type/shape/name mismatch for {d['name']}: {a.shape!r}")
    check(session.get_inputs(),definition["inputs"])
    check(session.get_outputs(),definition["outputs"])

def verify_parity(model,output):
    """Real CPU ONNX Runtime comparison against PyTorch.
    Tests 1-token, multi-step, batched and full-window numeric fixtures.
    No native runtime/browser admission or generated musical content.
    """
    import numpy as np
    import onnxruntime as ort
    output=Path(output);c=contract(model)
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    core=ort.InferenceSession(str(output/CORE_FILE),sess_options=opts,providers=["CPUExecutionProvider"])
    dur=ort.InferenceSession(str(output/DURATION_FILE),sess_options=opts,providers=["CPUExecutionProvider"])
    _check_session(core,c["core"]);_check_session(dur,c["duration"])
    core_torch=CausalGraph(model.eval());dur_torch=DurationGraph(model.eval())
    cases=[]
    for batch,length in [(1,1),(1,min(3,model.context_events)),(2,min(5,model.context_events)),(1,model.context_events)]:
        e,t,k,p=fixture_inputs(batch,length,model.config["d_model"])
        with torch.no_grad():
            ref=core_torch(e,t,k);dref=dur_torch(ref[2],p).numpy()
        actual=core.run(None,dict(events=e.numpy(),tempo=t.numpy(),conditions=k.numpy()))
        dactual=dur.run(None,dict(states=actual[2],selected_pitch=p.numpy()))[0]
        row=dict(batch=batch,events=length,outputs={})
        for name,a,b in zip(("stop_logits","pitch_logits","states","duration_logits"),[*actual,dactual],[*(x.numpy() for x in ref),dref]):
            if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.allclose(a,b,rtol=FP32_RTOL,atol=FP32_ATOL):
                raise ValueError("ONNX/PyTorch parity refusal: "+name)
            row["outputs"][name]=dict(max_absolute_error=float(np.max(np.abs(a-b))),shape=list(a.shape))
        cases.append(row)
    # Test same causal prefix with changed future rows and selected-pitch
    # dependent duration. No adapter can substitute a one-token generation.
    e,t,k,p=fixture_inputs(1,min(5,model.context_events),model.config["d_model"])
    changed=e.clone();changed[:,2:,:]=0
    a=core.run(None,dict(events=e.numpy(),tempo=t.numpy(),conditions=k.numpy()))
    b=core.run(None,dict(events=changed.numpy(),tempo=t.numpy(),conditions=k.numpy()))
    if any(not np.allclose(x[:,:2],y[:,:2],atol=FP32_ATOL,rtol=FP32_RTOL) for x,y in zip(a,b)):
        raise ValueError("Causal prefix parity refused")
    d1=dur.run(None,dict(states=a[2],selected_pitch=p.numpy()))[0]
    d2=dur.run(None,dict(states=a[2],selected_pitch=((p+1)%49).numpy()))[0]
    if np.array_equal(d1,d2):raise ValueError("Conditional duration path unchanged on numeric fixture")
    # Compare two reference windows after sliding over a longer numeric
    # sequence. This does not claim incremental cache equivalence.
    window=model.context_events
    e,t,k,p=fixture_inputs(1,window+2,model.config["d_model"])
    slide_cases=[]
    for offset in (1,2):
        w=e[:,offset:offset+window,:].clone();w[:,0]=torch.tensor(BOS)
        with torch.no_grad():ref_slide=core_torch(w,t,k)
        actual_slide=core.run(None,dict(events=w.numpy(),tempo=t.numpy(),conditions=k.numpy()))
        if any(not np.allclose(x.numpy(),y,atol=FP32_ATOL,rtol=FP32_RTOL) for x,y in zip(ref_slide,actual_slide)):
            raise ValueError("Reference context slide parity refused")
        slide_cases.append(dict(offset=offset,events=window,verified=True))
    report=dict(schema="rtttl-compound-onnx-parity-v1",status="executed",runtime=dict(torch=torch.__version__,onnxruntime=ort.__version__,provider="CPUExecutionProvider"),
        cases=cases,slide_cases=slide_cases,causal_prefix_verified=True,conditional_pitch_path_verified=True,
        actual_browser=False,actual_trained_model=False,browser_admitted=False,release_eligible=False)
    return report

def write_candidate_manifest(model,output,parity,*,fixture_only):
    """Synthetic proof manifest is explicitly non-admissible by browser/production."""
    if fixture_only is not True:raise ValueError("Trained export requires separate exact reviewed source/weights/release procedure")
    output=Path(output);metadata=contract(model)
    manifest=dict(schema=ABI,contract=metadata,parameters=model.parameter_count(),fixture_only=True,
        artifacts={f:dict(bytes=(output/f).stat().st_size,sha256=sha_file(output/f)) for f in (CORE_FILE,DURATION_FILE)},
        parity=parity,browser_admitted=False,release_eligible=False)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    return manifest
