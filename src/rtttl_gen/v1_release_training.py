"""Arm C: original V1 architecture freshly initialized on reviewed V2 data.
Uses original V1 two-token objective (including tempo), shared safe optimizer
boundary/resume logic and exact original event exposure. No legacy data reuse.
"""
from __future__ import annotations
import math
import random
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F
from .augment import legal_transpositions,transpose
from .tokenizer import EventTokenizer

class V1ReleaseDataset(Dataset):
    def __init__(self,songs,context_tokens=256,augment_semitones=0,seed=42):
        if type(context_tokens) is not int or context_tokens<4 or type(augment_semitones) is not int or not 0<=augment_semitones<=12:raise ValueError("Invalid V1 event window")
        self.songs=songs;self.tokenizer=EventTokenizer();self.context_tokens=context_tokens
        self.window_events=(context_tokens-2)//2
        self.context_events=self.window_events+1 # shared bucket/event denominator
        self.windows=[(i,start) for i,s in enumerate(songs) for start in range(0,len(s.events),self.window_events)]
        self.seed=seed;self.epoch=0;self.augment_semitones=augment_semitones
    def __len__(self):return len(self.windows)
    def set_epoch(self,epoch):self.epoch=epoch
    def __getitem__(self,i):
        j,start=self.windows[i];s=self.songs[j]
        if self.augment_semitones:
            rng=random.Random(self.seed+1000003*self.epoch+9176*j)
            s=transpose(s,rng.choice(legal_transpositions(s,max_semitones=self.augment_semitones)))
        end=min(start+self.window_events,len(s.events));ids=self.tokenizer.encode(s)
        seq=ids[:2]+ids[2+2*start:2+2*end]
        if end==len(s.events):seq.append(self.tokenizer.eos_id)
        targets=list(seq[1:])
        if start:targets[0]=-100 # repeated supplied BPM is not re-scored
        return dict(input_ids=torch.tensor(seq[:-1],dtype=torch.long),targets=torch.tensor(targets,dtype=torch.long))
def collate_v1_release(rows):
    if not rows:raise ValueError("Empty batch")
    width=max(len(r["input_ids"]) for r in rows)
    x=torch.zeros((len(rows),width),dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,r in enumerate(rows):
        n=len(r["input_ids"]);x[i,:n]=r["input_ids"];y[i,:n]=r["targets"]
    return dict(input_ids=x,targets=y)
def v1_group_counts(dataset,groups):
    events=targets=0
    for group in groups:
        for i in group:
            j,start=dataset.windows[i]
            end=min(start+dataset.window_events,len(dataset.songs[j].events))
            n=end-start;events+=n;targets+=2*n+int(start==0)+int(end==len(dataset.songs[j].events))
    return events,targets
def v1_release_loss(model,batch):
    target=batch["targets"];logits=model(batch["input_ids"]).float()
    if logits.shape[:-1]!=target.shape or logits.shape[-1]!=940:raise ValueError("V1 target/logit ABI mismatch")
    loss=F.cross_entropy(logits.reshape(-1,940),target.reshape(-1),ignore_index=-100,reduction="none").reshape_as(target)
    tok=EventTokenizer()
    # V1 contiguous vocabulary ranges known from exact tokenizer.
    pitch=(target>=tok.pitch_ids[0])&(target<=tok.rest_id)
    dur=(target>=tok.duration_ids[0])&(target<=tok.duration_ids[-1])
    bpm=(target>=tok.bpm_ids[0])&(target<=tok.bpm_ids[-1])
    eos=target==tok.eos_id
    active=target!=-100
    if not torch.equal(active,pitch|dur|bpm|eos) or int(pitch.sum())!=int(dur.sum()):
        raise ValueError("V1 target coverage drift")
    return dict(nll=loss.sum(),event_nll=loss[pitch|dur|eos].sum(),pitch_nll=loss[pitch].sum(),
        duration_nll=loss[dur].sum(),tempo_nll=loss[bpm].sum(),final_stop_nll=loss[eos].sum(),
        events=int(pitch.sum()),endings=int(eos.sum()),loss_denominator=int(active.sum()))
@torch.no_grad()
def v1_release_validate(model,dataset,batch_size,device):
    model.eval();tot=dict(nll=0.,event_nll=0.,pitch_nll=0.,duration_nll=0.,tempo_nll=0.,final_stop_nll=0.,events=0,endings=0,loss_denominator=0)
    for start in range(0,len(dataset),batch_size):
        b={k:v.to(device) for k,v in collate_v1_release([dataset[i] for i in range(start,min(start+batch_size,len(dataset)))]).items()}
        r=v1_release_loss(model,b)
        for k in tot:tot[k]+=r[k].item() if isinstance(r[k],torch.Tensor) else r[k]
    if not tot["events"] or not math.isfinite(tot["event_nll"]) or not math.isfinite(tot["nll"]):raise ValueError("Invalid V1 validation")
    return dict(**tot,bits_per_event=tot["event_nll"]/(math.log(2)*tot["events"]),
        token_cross_entropy_nats=tot["nll"]/tot["loss_denominator"])
