"""Compact V2 causal decoder. One state update per consumed musical event."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from .compound_tokenizer import CompoundTokenizer, PITCH_PAD, PITCH_REST, DURATION_PAD
from .transformer import DecoderBlock, count_parameters

class CompoundTransformer(nn.Module):
    def __init__(self,context_events=256,d_model=192,n_layers=4,n_heads=6,dropout=.1):
        super().__init__()
        if type(context_events) is not int or not 2<=context_events<=1024 or d_model<16 or n_layers<1 or n_heads<1 or d_model%n_heads or not 0<=dropout<1:
            raise ValueError("Invalid compound architecture")
        self.context_events=context_events
        self.config=dict(context_events=context_events,d_model=d_model,n_layers=n_layers,n_heads=n_heads,dropout=dropout)
        self.pitch=nn.Embedding(51,d_model,padding_idx=PITCH_PAD)
        self.interval=nn.Embedding(99,d_model,padding_idx=98)
        self.duration=nn.Embedding(14,d_model,padding_idx=DURATION_PAD)
        self.rhythmic_position=nn.Embedding(35,d_model,padding_idx=34)
        self.position=nn.Embedding(context_events,d_model)
        self.tempo=nn.Sequential(nn.Linear(1,d_model),nn.Tanh(),nn.Linear(d_model,d_model))
        self.controls=nn.ModuleList(nn.Embedding(n,d_model) for n in (13,3,17,7))
        self.dropout=nn.Dropout(dropout)
        self.blocks=nn.ModuleList(DecoderBlock(d_model,n_heads,dropout) for _ in range(n_layers))
        self.norm=nn.LayerNorm(d_model)
        self.stop_head=nn.Linear(d_model,2) # 0 continue, 1 end
        self.pitch_head=nn.Linear(d_model,49)
        # Duration factor is conditioned on selected pitch/rest, not its
        # duration or future context. Separate selected-pitch embedding.
        self.chosen_pitch=nn.Embedding(49,d_model)
        self.duration_head=nn.Sequential(nn.Linear(d_model, d_model),nn.GELU(),nn.Linear(d_model,12))
        self.apply(self._init)
        for m in (self.pitch,self.interval,self.duration,self.rhythmic_position):
            with torch.no_grad():m.weight[m.padding_idx].zero_()
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
    def states(self,events,tempo,conditions):
        if events.ndim!=3 or events.shape[-1]!=4 or not 1<=events.shape[1]<=self.context_events:
            raise ValueError("Expected consumed event rows [B,T,4]")
        b,t,_=events.shape
        if tempo.shape!=(b,1) or conditions.shape!=(b,4):
            raise ValueError("Invalid supplied tempo/condition shape")
        p,i,d,r=events.unbind(-1)
        x=self.pitch(p)+self.interval(i)+self.duration(d)+self.rhythmic_position(r)
        x=x+self.position(torch.arange(t,device=events.device))
        c=self.tempo(tempo.to(x.dtype))
        for j,emb in enumerate(self.controls):c=c+emb(conditions[:,j])
        x=self.dropout(x+c[:,None,:])
        for block in self.blocks:x=block(x)
        return self.norm(x)
    def duration_logits(self,states,selected_pitch):
        if selected_pitch.shape!=states.shape[:-1]:
            raise ValueError("Selected pitch shape must match causal states")
        return self.duration_head(states+self.chosen_pitch(selected_pitch))
    def forward(self,events,tempo,conditions,selected_pitch=None):
        states=self.states(events,tempo,conditions)
        result=dict(stop_logits=self.stop_head(states),pitch_logits=self.pitch_head(states),states=states)
        if selected_pitch is not None:result["duration_logits"]=self.duration_logits(states,selected_pitch)
        return result
    def parameter_count(self,trainable_only=False):return count_parameters(self,trainable_only)

def compound_loss(model,batch):
    """Joint NLL: stop vs continue, pitch/rest, then conditional duration.
    Padding and nonfinal window terminals use -100 and never enter loss.
    A selected target pitch is used solely by the duration head.
    Return unnormalized terms for correct gradient accumulation by events.
    """
    stop=batch["target_stop"];pitch=batch["target_pitch"];duration=batch["target_duration"]
    cont=stop==0;end=stop==1
    if not torch.equal(cont,pitch!=-100) or not torch.equal(cont,duration!=-100) or bool(((stop!=0)&(stop!=1)&(stop!=-100)).any()):
        raise ValueError("Compound target mask inconsistent")
    selected=torch.where(cont,pitch,torch.zeros_like(pitch))
    out=model(batch["events"],batch["tempo"],batch["conditions"],selected)
    def ce(logits,target):
        return F.cross_entropy(logits.reshape(-1,logits.shape[-1]).float(),target.reshape(-1),ignore_index=-100,reduction="sum")
    stop_nll=ce(out["stop_logits"],stop)
    pitch_nll=ce(out["pitch_logits"],pitch)
    duration_nll=ce(out["duration_logits"],duration)
    final_stop_nll=ce(out["stop_logits"],torch.where(end,stop,torch.full_like(stop,-100)))
    events=int(cont.sum().item());endings=int(end.sum().item())
    return dict(nll=stop_nll+pitch_nll+duration_nll,stop_nll=stop_nll,pitch_nll=pitch_nll,duration_nll=duration_nll,
                final_stop_nll=final_stop_nll,events=events,endings=endings,loss_denominator=events,
                loss=(stop_nll+pitch_nll+duration_nll)/max(1,events))
