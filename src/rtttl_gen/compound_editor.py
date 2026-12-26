"""Experimental bidirectional pitch editor, not a generative causal model.

Inputs contain observed/corrupted pitch, exact rhythm, and explicit selection
mask only. Absolute target pitch and original interval features never enter
the encoder. Tempo/rest/rhythm/outside-selection locks are code-owned.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import math
import random
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from .rtttl import Song,Event,MIN_PITCH,MAX_PITCH,DURATIONS
from .compound_tokenizer import CompoundTokenizer,PITCH_REST
from .transformer import count_parameters

MASK=49
PAD=50
SCHEMA="rtttl-compound-editor-v1"

@dataclass(frozen=True)
class EditorExample:
    source:Song
    observed_pitch_ids:tuple[int,...]
    start:int
    end:int
    context_start:int
    context_end:int
    corruption:str

def _selection(song,start,end,context_events):
    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(song.events) or end-start>16:
        raise ValueError("Select 1–16 exact physical event indexes")
    if type(context_events) is not int or not 16<=context_events<=512:
        raise ValueError("Invalid editor context bound")
    if not any(e.pitch is not None for e in song.events[start:end]):raise ValueError("No editable pitches in selection")
    span=end-start
    left=min(start,(context_events-span)//2)
    right=min(len(song.events)-end,context_events-span-left)
    left=min(start,context_events-span-right)
    return start-left,end+right

def make_example(song,start,end,*,context_events=256,seed=42,corruption="masked"):
    """Original numeric training corruption; no target-derived features."""
    lo,hi=_selection(song,start,end,context_events)
    if corruption not in ("masked","semitone","octave","mixed","clean"):raise ValueError("Unknown corruption")
    rng=random.Random(seed)
    ids=[PITCH_REST if e.pitch is None else e.pitch-MIN_PITCH for e in song.events]
    for i in range(start,end):
        if ids[i]==PITCH_REST:continue
        mode=rng.choice(("masked","semitone","octave","clean")) if corruption=="mixed" else corruption
        if mode=="masked":ids[i]=MASK
        elif mode!="clean":
            shift=1 if mode=="semitone" else 12
            candidates=[ids[i]+d for d in (shift,-shift) if 0<=ids[i]+d<48]
            if not candidates:raise ValueError("No legal corruption")
            ids[i]=rng.choice(candidates)
    return EditorExample(song,tuple(ids),start,end,lo,hi,corruption)

def observed_example(song,start,end,*,context_events=256,observations=None):
    """Inference observes input notes or explicit uncertain/masked pitches.
    Only selected pitched positions can be supplied a replacement observation.
    No target label is inferred from original recording.
    """
    lo,hi=_selection(song,start,end,context_events)
    ids=[PITCH_REST if e.pitch is None else e.pitch-MIN_PITCH for e in song.events]
    for idx,value in (observations or {}).items():
        if type(idx) is not int or not start<=idx<end or ids[idx]==PITCH_REST or type(value) is not int or not (0<=value<48 or value==MASK):
            raise ValueError("Observation attempts to alter locked/non-pitched position")
        ids[idx]=value
    return EditorExample(song,tuple(ids),start,end,lo,hi,"observed")

def editor_tensors(example,*,training=False):
    """Produce context tensors. Target labels are returned separately only
    in training mode. No original pitch column for corrupted selected notes.
    """
    s=example.source;lo,hi=example.context_start,example.context_end
    if len(example.observed_pitch_ids)!=len(s.events):raise ValueError("Observation roster mismatch")
    # Recheck locks even when caller supplies a manually constructed example.
    _selection(s,example.start,example.end,max(16,hi-lo))
    if not (0<=lo<=example.start<example.end<=hi<=len(s.events) and hi-lo<=512):
        raise ValueError("Invalid editor window")
    p=[];rh=[];selection=[];target=[]
    for i,e in enumerate(s.events):
        obs=example.observed_pitch_ids[i];truth=PITCH_REST if e.pitch is None else e.pitch-MIN_PITCH
        selected=example.start<=i<example.end and e.pitch is not None
        if type(obs) is not int or not 0<=obs<=MASK or selected and obs==PITCH_REST or not selected and obs!=truth:
            raise ValueError("Observed pitch violates selection or rest lock")
        if not lo<=i<hi:continue
        p.append(obs);rh.append(DURATIONS.index(e.duration)*2+int(e.dotted));selection.append(int(selected))
        target.append(truth if selected else -100)
    result=dict(pitch=torch.tensor(p,dtype=torch.long),rhythm=torch.tensor(rh,dtype=torch.long),
        selection=torch.tensor(selection,dtype=torch.long),tempo=torch.tensor([CompoundTokenizer.normalized_tempo(s.bpm)],dtype=torch.float32),
        valid=torch.ones(len(p),dtype=torch.bool))
    if training:result["target_pitch"]=torch.tensor(target,dtype=torch.long)
    return result

def collate_editor(rows):
    if not rows:raise ValueError("Empty editor batch")
    n=len(rows);t=max(len(r["pitch"]) for r in rows)
    target_present="target_pitch" in rows[0]
    if any(("target_pitch" in r)!=target_present for r in rows):raise ValueError("Mixed training/inference rows")
    result=dict(pitch=torch.full((n,t),PAD,dtype=torch.long),rhythm=torch.full((n,t),12,dtype=torch.long),
        selection=torch.zeros((n,t),dtype=torch.long),valid=torch.zeros((n,t),dtype=torch.bool),
        tempo=torch.stack([r["tempo"] for r in rows]))
    if target_present:result["target_pitch"]=torch.full((n,t),-100,dtype=torch.long)
    for i,r in enumerate(rows):
        for k in ("pitch","rhythm","selection","valid")+(("target_pitch",) if target_present else ()):
            result[k][i,:len(r["pitch"])]=r[k]
    return result

class EditorDataset(Dataset):
    """One seeded span per song/epoch with explicit corruption type and clean controls."""
    def __init__(self,songs,context_events=256,seed=42,clean_fraction=.2):
        if not 0<=clean_fraction<=1:raise ValueError("Invalid clean fraction")
        self.songs=[s for s in songs if any(e.pitch is not None for e in s.events)]
        if not self.songs:raise ValueError("No pitched editor fixtures")
        self.context_events=context_events;self.seed=seed;self.epoch=0;self.clean_fraction=clean_fraction
    def set_epoch(self,epoch):self.epoch=epoch
    def __len__(self):return len(self.songs)
    def __getitem__(self,i):
        s=self.songs[i];seed=self.seed+1000003*self.epoch+9176*i;rng=random.Random(seed)
        anchor=rng.choice([j for j,e in enumerate(s.events) if e.pitch is not None])
        size=rng.randint(1,min(16,len(s.events)))
        start=max(0,min(anchor-rng.randint(0,size-1),len(s.events)-size))
        corruption="clean" if rng.random()<self.clean_fraction else rng.choice(("masked","semitone","octave","mixed"))
        return editor_tensors(make_example(s,start,start+size,context_events=self.context_events,seed=seed,corruption=corruption),training=True)

class BidirectionalEditor(nn.Module):
    def __init__(self,context_events=256,d_model=256,n_layers=6,n_heads=8,dropout=.1):
        super().__init__()
        if not 16<=context_events<=512 or d_model<16 or not 1<=n_layers<=10 or n_heads<1 or d_model%n_heads or not 0<=dropout<1:raise ValueError("Invalid editor shape")
        self.context_events=context_events
        self.config=dict(context_events=context_events,d_model=d_model,n_layers=n_layers,n_heads=n_heads,dropout=dropout)
        self.pitch=nn.Embedding(51,d_model,padding_idx=PAD)
        self.rhythm=nn.Embedding(13,d_model,padding_idx=12)
        self.selection=nn.Embedding(2,d_model)
        self.pos=nn.Embedding(context_events,d_model)
        self.tempo=nn.Sequential(nn.Linear(1,d_model),nn.Tanh(),nn.Linear(d_model,d_model))
        self.blocks=nn.ModuleList(nn.TransformerEncoderLayer(d_model,n_heads,4*d_model,dropout,activation="gelu",batch_first=True,norm_first=True) for _ in range(n_layers))
        self.norm=nn.LayerNorm(d_model);self.head=nn.Linear(d_model,48)
    def parameter_count(self,trainable_only=False):return count_parameters(self,trainable_only)
    def forward(self,pitch,rhythm,selection,tempo,valid):
        if pitch.ndim!=2 or pitch.shape!=rhythm.shape or pitch.shape!=selection.shape or pitch.shape!=valid.shape or tempo.shape!=(pitch.shape[0],1) or not 1<=pitch.shape[1]<=self.context_events or valid.dtype!=torch.bool:
            raise ValueError("Invalid explicit editor input")
        if not bool(valid.any(dim=1).all()):raise ValueError("All-padded editor input")
        x=self.pitch(pitch)+self.rhythm(rhythm)+self.selection(selection)+self.pos(torch.arange(pitch.shape[1],device=pitch.device))+self.tempo(tempo)[:,None,:]
        for block in self.blocks:x=block(x,src_key_padding_mask=~valid,is_causal=False)
        return self.head(self.norm(x))

def editor_loss(model,batch):
    inputs={k:batch[k] for k in ("pitch","rhythm","selection","tempo","valid")}
    targets=batch["target_pitch"]
    selected=(batch["selection"]==1)&batch["valid"]
    if not torch.equal(targets!=-100,selected) or not bool(((targets==-100)|((targets>=0)&(targets<48))).all()):
        raise ValueError("Editor target mask mismatch")
    logits=model(**inputs)
    n=int(selected.sum().item())
    if not n:raise ValueError("No selected pitches")
    nll=F.cross_entropy(logits.reshape(-1,48).float(),targets.reshape(-1),ignore_index=-100,reduction="sum")
    ranking=logits.topk(3,dim=-1).indices
    top1=ranking[...,0]==targets;top3=(ranking==targets[...,None]).any(dim=-1)
    # Original/observed clean note kept is a valid result; masks aren't edits.
    observed=batch["pitch"];clean=selected&(observed==targets);wrong=selected&(observed!=targets)&(observed!=MASK)
    complete_spans=(top1|~selected).all(dim=1)
    return dict(nll=nll,loss=nll/n,targets=n,top1=int((top1&selected).sum()),top3=int((top3&selected).sum()),
        spans=int(selected.any(dim=1).sum()),exact_spans=int(complete_spans.sum()),
        clean_notes=int(clean.sum()),false_clean_edits=int((clean&~top1).sum()),
        corrupted_notes=int(wrong.sum()),corrected_corruptions=int((wrong&top1).sum()),
        masked_notes=int((selected&(observed==MASK)).sum()))

def restore_selected(source,start,end,replacement):
    """Apply only explicit selected pitched replacements; everything else exact."""
    _selection(source,start,end,max(16,end-start))
    if not isinstance(replacement,dict):raise ValueError("Explicit replacement mapping required")
    events=list(source.events)
    for i,p in replacement.items():
        if type(i) is not int or not start<=i<end or events[i].pitch is None or type(p) is not int or not MIN_PITCH<=p<=MAX_PITCH:
            raise ValueError("Attempted change outside selected pitched events")
        e=events[i];events[i]=Event(p,e.duration,e.dotted)
    from dataclasses import replace
    return replace(source,events=tuple(events))

@torch.no_grad()
def suggest_pitch_repairs(model,example,device="cpu"):
    """Return in-memory candidate IDs/ranks only; unchanged always included.
    No audio/RTTTL output or release authority. Caller selects before restore.
    """
    if example.corruption!="observed":raise ValueError("Inference requires explicitly observed input")
    b={k:v.to(device) for k,v in collate_editor([editor_tensors(example)]).items()}
    was_training=model.training;model.eval()
    try:
        logits=model(**b)
        rankings=torch.argsort(logits[0],dim=-1,descending=True,stable=True)[:,:3].cpu().tolist()
        result={}
        for i in range(example.start,example.end):
            event=example.source.events[i]
            if event.pitch is None:continue
            top=[p+MIN_PITCH for p in rankings[i-example.context_start]]
            result[i]=dict(unchanged=event.pitch,top3=top,alternatives=list(dict.fromkeys([event.pitch,*top])))
        return result
    finally:model.train(was_training)
