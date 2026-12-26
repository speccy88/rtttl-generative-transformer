"""V2 event sampler; internal symbolic representation only, no playback/export.

The caller must separately screen originality/rights before rendering or
distributing any generated content. Never use missing protected material as
a continuation request. Tests use an original deterministic numeric fixture.
"""
from __future__ import annotations
import math
import torch
from .compound_tokenizer import (BOS, CompoundTokenizer, CompoundSong, Conditions,
    PITCH_REST, INTERVAL_UNKNOWN, INTERVAL_REST, POSITION_UNKNOWN)

def _probs(logits,temperature,top_k=0,top_p=1.0,allowed=None):
    if logits.ndim!=1 or not bool(torch.isfinite(logits).all()):raise ValueError("Invalid finite logits")
    logits=logits.detach().float().cpu()/temperature
    if allowed is not None:
        mask=torch.zeros(logits.numel(),dtype=torch.bool)
        mask[allowed]=True;logits=logits.masked_fill(~mask,float("-inf"))
    # Stable ordering ensures tied logits resolve by lower ID.
    order=torch.argsort(logits,descending=True,stable=True)
    if top_k:
        logits[order[top_k:]]=float("-inf")
    if not bool(torch.isfinite(logits).any()):raise ValueError("Empty legal support")
    if top_p<1:
        sorted_probs=torch.softmax(logits[order],dim=0)
        crossing=(sorted_probs.cumsum(0)-sorted_probs)>=top_p
        logits[order[crossing]]=float("-inf")
    return torch.softmax(logits,dim=0)

def _draw(probs,rng):
    return int(torch.multinomial(probs,1,generator=rng).item())

def _visible(rows,context):
    # Match training window: BOS with at most context-1 consumed events.
    rows=list(rows[-(context-1):])
    for i,(p,it,d,r) in enumerate(rows):
        if p!=PITCH_REST:
            rows[i]=(p,INTERVAL_UNKNOWN,d,r);break
    return [BOS]+rows

@torch.no_grad()
def sample_compound(model,*,bpm,seed=42,conditions=None,prefix=None,min_events=16,max_events=64,
                    temperature=.8,top_k=20,top_p=.95,repetition_penalty=0.,
                    max_pitch_run=0,strict_key=False,device="cpu",cancelled=lambda:False,comparison_repetition=None):
    """Return in-memory symbolic candidate and scalar diagnostics, no file/audio.
    Stop is sampled independently before pitch truncation. At the length
    ceiling EOS is forced (same definition as historical V1). A supplied
    prefix remains exact; min/max refer to newly appended musical events.
    """
    if (type(seed) is not int or not 0<=seed<2**63 or type(min_events) is not int or type(max_events) is not int
        or not 1<=min_events<=max_events<=256 or type(top_k) is not int or not 0<=top_k<=49
        or not math.isfinite(temperature) or temperature<=0 or not math.isfinite(top_p) or not 0<top_p<=1
        or not math.isfinite(repetition_penalty) or repetition_penalty<0 or type(max_pitch_run) is not int or not 0<=max_pitch_run<=16):
        raise ValueError("Invalid bounded compound decoding settings")
    if comparison_repetition is not None:
        if repetition_penalty!=0 or max_pitch_run!=0 or not isinstance(comparison_repetition,dict) or set(comparison_repetition)!={"repetition_penalty","repetition_window","max_pitch_run","max_motif_repeats","max_motif_length"}:
            raise ValueError("Explicit separate comparison repetition policy required")
        x=comparison_repetition
        if type(x["repetition_penalty"]) not in (int,float) or not math.isfinite(x["repetition_penalty"]) or not 1<=x["repetition_penalty"]<=4 or any(type(x[k]) is not int or not lo<=x[k]<=hi for k,lo,hi in (("repetition_window",1,64),("max_pitch_run",0,16),("max_motif_repeats",0,16),("max_motif_length",2,16))) or x["max_motif_repeats"]==1:
            raise ValueError("Invalid bounded comparison filter")
        from .generation import repetition_filter
    t=CompoundTokenizer()
    tempo=t.normalized_tempo(bpm);cond=conditions or Conditions()
    if not isinstance(cond,Conditions):raise ValueError("Explicit conditions required")
    if strict_key and (cond.tonic==12 or cond.mode==2):raise ValueError("Strict key requires declared tonic/mode")
    rows=[]
    if prefix is not None:
        if not isinstance(prefix,CompoundSong) or prefix.bpm!=bpm or prefix.conditions!=cond:raise ValueError("Prefix tempo and conditions must remain exact")
        t.decode(prefix);rows.extend(prefix.rows)
    original=len(rows)
    if original+max_events>1024:raise ValueError("Combined event allocation bound")
    previous=next((r[0] for r in reversed(rows) if r[0]!=PITCH_REST),None)
    rng=torch.Generator(device="cpu").manual_seed(seed)
    diagnostics=dict(stop_probability_before_filter_sum=0.,stop_decisions=0,minimum_stop_suppressions=0,
        pitch_run_blocks=0,penalty_steps=0,motif_blocks=0,forced_eos=False,context_events=model.context_events,generated_events=0)
    mode_before=model.training;model.eval()
    try:
        for n in range(max_events+1):
            if cancelled():raise InterruptedError("Compound inference cancelled")
            a=torch.tensor([_visible(rows,model.context_events)],dtype=torch.long,device=device)
            b=torch.tensor([[tempo]],dtype=torch.float32,device=device)
            c=torch.tensor([cond.ids()],dtype=torch.long,device=device)
            out=model(a,b,c)
            if cancelled():raise InterruptedError("Compound inference cancelled")
            stop=_probs(out["stop_logits"][0,-1],temperature)
            diagnostics["stop_probability_before_filter_sum"]+=float(stop[1])
            diagnostics["stop_decisions"]+=1
            if n>=max_events:
                diagnostics["forced_eos"]=True;break
            if n>=min_events:
                if _draw(stop,rng)==1:break
            else:diagnostics["minimum_stop_suppressions"]+=1
            logits=out["pitch_logits"][0,-1].detach().clone()
            allowed=list(range(49))
            if strict_key:
                scale=(0,2,4,5,7,9,11) if cond.mode==0 else (0,2,3,5,7,8,10)
                allowed=[p for p in allowed if p==PITCH_REST or (p-cond.tonic)%12 in scale]
            recent=[r[0] for r in rows[-16:]]
            if repetition_penalty and recent:
                for pitch in set(recent):logits[pitch]-=repetition_penalty
                diagnostics["penalty_steps"]+=1
            if max_pitch_run and len(recent)>=max_pitch_run and len(set(recent[-max_pitch_run:]))==1:
                if recent[-1] in allowed:
                    allowed.remove(recent[-1]);diagnostics["pitch_run_blocks"]+=1
            if comparison_repetition is not None:
                logits,allowed,counts=repetition_filter(logits,allowed,[r[0] for r in rows],**comparison_repetition)
                for key,value in counts.items():diagnostics[key]+=value
            pitch=_draw(_probs(logits,temperature,top_k,top_p,allowed),rng)
            state=out["states"][:,-1:,:]
            chosen=torch.tensor([[pitch]],dtype=torch.long,device=device)
            duration=_draw(_probs(model.duration_logits(state,chosen)[0,0],temperature,min(top_k,12),top_p),rng)
            if cancelled():raise InterruptedError("Compound inference cancelled")
            interval=INTERVAL_REST if pitch==PITCH_REST else INTERVAL_UNKNOWN if previous is None else pitch-previous+47
            if pitch!=PITCH_REST:previous=pitch
            rows.append((pitch,interval,duration,POSITION_UNKNOWN))
        candidate=CompoundSong(bpm,tuple(rows),cond)
        t.decode(candidate) # independent exact representation validation
        diagnostics["generated_events"]=len(rows)-original
        return candidate,diagnostics
    finally:model.train(mode_before)
