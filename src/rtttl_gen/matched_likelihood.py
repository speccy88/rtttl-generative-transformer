"""Common teacher-forced event likelihood; no sampling, rendering or note output.

Both representations see exactly the same supplied BPM and 127-event
nonoverlapping windows; artificial window endings are never targets.
"""
from __future__ import annotations
import math
import torch
from torch.nn import functional as F
from .tokenizer import EventTokenizer
from .compound_dataset import CompoundDataset, collate_compound
from .v1_release_training import V1ReleaseDataset, collate_v1_release

from .matched_protocol import CONTEXT_EVENTS,PROTOCOL,PROTOCOL_SHA256

def _nll(logits, target, legal=None):
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite prediction")
    logits=logits.float()
    if legal is not None:
        mask=torch.zeros(logits.shape[-1],dtype=torch.bool,device=logits.device)
        mask[legal]=True
        if not bool(mask[target].all()):raise ValueError("Target outside legal support")
        logits=logits.masked_fill(~mask,-torch.inf)
    loss=F.cross_entropy(logits,target,reduction="sum")
    if not bool(torch.isfinite(loss)):raise ValueError("Nonfinite NLL")
    return float(loss)

@torch.no_grad()
def evaluate_matched(model,songs,*,representation,device,batch_size=4):
    """Evaluate authorized held-out songs in memory. No data loading or selection."""
    if type(batch_size) is not int or not 1<=batch_size<=32 or not songs:
        raise ValueError("Nonempty explicit evaluation roster and bounded batch required")
    if representation=="v1":
        if model.context_length<256:raise ValueError("Insufficient V1 context")
        ds=V1ReleaseDataset(songs,256);collate=collate_v1_release
    elif representation=="compound":
        if model.context_events<128:raise ValueError("Insufficient compound context")
        ds=CompoundDataset(songs,128);collate=collate_compound
    else:raise ValueError("Unknown representation")
    raw=legal=0.;events=endings=0
    before=model.training;model.eval()
    try:
        for start in range(0,len(ds),batch_size):
            b={k:v.to(device) for k,v in collate([ds[i] for i in range(start,min(start+batch_size,len(ds)))]).items()}
            if representation=="v1":
                t=EventTokenizer();y=b["targets"];z=model(b["input_ids"])
                if z.shape!=(*y.shape,t.vocab_size):raise ValueError("V1 ABI mismatch")
                pitch=(y>=t.pitch_ids[0])&(y<=t.rest_id)
                dur=(y>=t.duration_ids[0])&(y<=t.duration_ids[-1])
                end=y==t.eos_id
                bpm=(y>=t.bpm_ids[0])&(y<=t.bpm_ids[-1])
                if not torch.equal(y!=-100,pitch|dur|end|bpm) or int(pitch.sum())!=int(dur.sum()):
                    raise ValueError("V1 target roster drift")
                for mask,allowed in ((pitch|end,t.event_start_ids+[t.eos_id]),(dur,t.duration_ids)):
                    if not bool(mask.any()):continue
                    raw+=_nll(z[mask],y[mask]);legal+=_nll(z[mask],y[mask],allowed)
                events+=int(pitch.sum());endings+=int(end.sum())
            else:
                stop=b["target_stop"];p=b["target_pitch"];d=b["target_duration"];cont=stop==0;end=stop==1
                if not torch.equal(cont,p!=-100) or not torch.equal(cont,d!=-100) or bool(((stop!=-100)&~cont&~end).any()):
                    raise ValueError("Compound target roster drift")
                z=model(b["events"],b["tempo"],b["conditions"],torch.where(cont,p,torch.zeros_like(p)))
                for k,width,mask,target in (("stop_logits",2,cont|end,stop),("pitch_logits",49,cont,p),("duration_logits",12,cont,d)):
                    if z[k].shape!=(*stop.shape,width):raise ValueError("Compound ABI mismatch")
                    if bool(mask.any()):
                        loss=_nll(z[k][mask],target[mask]);raw+=loss;legal+=loss
                events+=int(cont.sum());endings+=int(end.sum())
        if events!=sum(len(s.events) for s in songs) or endings!=len(songs):
            raise ValueError("Exact musical event or ending coverage drift")
        if not all(math.isfinite(x) and x>=0 for x in (raw,legal)) or legal>raw+1e-5:
            raise ValueError("Invalid event likelihood")
        return dict(protocol_sha256=PROTOCOL_SHA256,representation=representation,
            events=events,endings=endings,windows=len(ds),raw_joint_nll_nats=raw,
            legal_joint_nll_nats=legal,raw_bits_per_event=raw/math.log(2)/events,
            legal_bits_per_event=legal/math.log(2)/events,
            extra_illegal_mass_penalty_bits_per_event=max(0.,raw-legal)/math.log(2)/events,
            generated_output=False,release_authorized=False)
    finally:model.train(before)
