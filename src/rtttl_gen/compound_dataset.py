"""Version 2 event-aligned windows and deterministic, training-only controls."""
from __future__ import annotations
import random
import torch
from torch.utils.data import Dataset
from .augment import legal_transpositions, transpose
from .compound_tokenizer import CompoundTokenizer, Conditions, BOS, PAD, INTERVAL_UNKNOWN, INTERVAL_REST, PITCH_REST

class CompoundDataset(Dataset):
    def __init__(self,songs,context_events=256,conditions=None,positions=None,control_dropout=0.,seed=42,augment_semitones=0):
        if type(context_events) is not int or context_events<2 or not 0<=control_dropout<=1:
            raise ValueError("Invalid event window/condition dropout")
        if conditions is not None and len(conditions)!=len(songs) or positions is not None and len(positions)!=len(songs):
            raise ValueError("Song/condition roster mismatch")
        if type(augment_semitones) is not int or not 0<=augment_semitones<=12:raise ValueError("Invalid training transpose limit")
        self.augment_semitones=augment_semitones
        self.songs=songs;self.context_events=context_events;self.tokenizer=CompoundTokenizer()
        self.conditions=conditions;self.positions=positions;self.control_dropout=control_dropout;self.seed=seed;self.epoch=0
        # One extra terminal state for the last event; each original event
        # occurs exactly once as target. No artificial EOS per window.
        self.windows=[(i,j) for i,s in enumerate(songs) for j in range(0,len(s.events),context_events-1)]
    def __len__(self):return len(self.windows)
    def set_epoch(self,epoch):self.epoch=epoch
    def __getitem__(self,index):
        i,start=self.windows[index];song=self.songs[i]
        cond=self.conditions[i] if self.conditions is not None else Conditions()
        if cond is None:cond=Conditions()
        rng=random.Random(self.seed+1000003*self.epoch+9176*i)
        if self.augment_semitones:
            shift=rng.choice(legal_transpositions(song,max_semitones=self.augment_semitones))
            song=transpose(song,shift)
            if cond.tonic!=12:
                cond=Conditions((cond.tonic+shift)%12,cond.mode,cond.meter_numerator,cond.meter_denominator)
        if rng.random()<self.control_dropout:cond=Conditions()
        enc=self.tokenizer.encode(song,cond,self.positions[i] if self.positions is not None else None)
        limit=min(start+self.context_events-1,len(enc.rows));rows=list(enc.rows[start:limit])
        # A fresh window has no previous sounding pitch; the first sounding
        # consumed event's interval must not carry unavailable earlier context.
        if start:
            for k,(p,it,d,r) in enumerate(rows):
                if p!=PITCH_REST:
                    rows[k]=(p,INTERVAL_UNKNOWN,d,r);break
        inputs=[BOS]+rows
        stop=[0]*len(rows)+[1 if limit==len(enc.rows) else -100]
        pitch=[r[0] for r in rows]+[-100]
        duration=[r[2] for r in rows]+[-100]
        return dict(events=torch.tensor(inputs,dtype=torch.long),tempo=torch.tensor([self.tokenizer.normalized_tempo(enc.bpm)],dtype=torch.float32),
            conditions=torch.tensor(cond.ids(),dtype=torch.long),target_stop=torch.tensor(stop,dtype=torch.long),
            target_pitch=torch.tensor(pitch,dtype=torch.long),target_duration=torch.tensor(duration,dtype=torch.long))
def collate_compound(rows):
    """Trim batch width to actual longest event sequence; right pad safely."""
    if not rows:raise ValueError("Empty compound batch")
    b=len(rows);width=max(len(r["events"]) for r in rows)
    events=torch.tensor(PAD,dtype=torch.long).view(1,1,4).expand(b,width,4).clone()
    targets={k:torch.full((b,width),-100,dtype=torch.long) for k in ("target_stop","target_pitch","target_duration")}
    for i,row in enumerate(rows):
        n=len(row["events"]);events[i,:n]=row["events"]
        for k in targets:targets[k][i,:n]=row[k]
    return dict(events=events,tempo=torch.stack([r["tempo"] for r in rows]),conditions=torch.stack([r["conditions"] for r in rows]),**targets)
