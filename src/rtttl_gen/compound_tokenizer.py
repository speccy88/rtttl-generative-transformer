"""Version 2 compound event representation, separate from V1 token IDs.

No melody corpus or generated music is included. All event features describe
only consumed events; unknown position, key and meter are explicit.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from .rtttl import Event, Song, DURATIONS, MIN_BPM, MAX_BPM, MIN_PITCH, MAX_PITCH

PITCH_REST=48
PITCH_BOS=49
PITCH_PAD=50
INTERVAL_UNKNOWN=95
INTERVAL_REST=96
INTERVAL_BOS=97
INTERVAL_PAD=98
DURATION_BOS=12
DURATION_PAD=13
POSITION_UNKNOWN=32
POSITION_BOS=33
POSITION_PAD=34
UNKNOWN_TONIC=12
UNKNOWN_MODE=2
UNKNOWN_METER_NUM=0
UNKNOWN_METER_DEN=0
PAD=(PITCH_PAD,INTERVAL_PAD,DURATION_PAD,POSITION_PAD)
BOS=(PITCH_BOS,INTERVAL_BOS,DURATION_BOS,POSITION_BOS)
SCHEMA="rtttl-compound-event-v2.0"

@dataclass(frozen=True)
class Conditions:
    """Only supplied labels, never recovered from target events by this class."""
    tonic:int=UNKNOWN_TONIC
    mode:int=UNKNOWN_MODE
    meter_numerator:int=UNKNOWN_METER_NUM
    meter_denominator:int=UNKNOWN_METER_DEN
    def __post_init__(self):
        if type(self.tonic) is not int or not 0<=self.tonic<=12 or type(self.mode) is not int or not 0<=self.mode<=2:
            raise ValueError("Invalid tonic/mode condition")
        if type(self.meter_numerator) is not int or not 0<=self.meter_numerator<=16 or type(self.meter_denominator) is not int or self.meter_denominator not in (0,1,2,4,8,16,32):
            raise ValueError("Invalid meter")
        if (self.meter_numerator==0)!=(self.meter_denominator==0):
            raise ValueError("Partial meter must remain unknown")
    def ids(self):
        return self.tonic,self.mode,self.meter_numerator,(0,1,2,4,8,16,32).index(self.meter_denominator)

@dataclass(frozen=True)
class CompoundSong:
    bpm:int
    rows:tuple[tuple[int,int,int,int],...]
    conditions:Conditions=Conditions()

class CompoundTokenizer:
    VERSION=2
    schema=SCHEMA
    pitch_classes=49  # pitches and rest; excludes BOS/PAD
    duration_classes=12
    def to_dict(self):
        return dict(version=2,schema=SCHEMA,pitch_range=[MIN_PITCH,MAX_PITCH],pitch_rest=PITCH_REST,
            pitch_bos=PITCH_BOS,pitch_pad=PITCH_PAD,interval_range=[-47,47],interval_unknown=INTERVAL_UNKNOWN,
            interval_rest=INTERVAL_REST,interval_bos=INTERVAL_BOS,interval_pad=INTERVAL_PAD,
            durations=list(DURATIONS),duration_bos=DURATION_BOS,duration_pad=DURATION_PAD,
            position_bins=32,position_unknown=POSITION_UNKNOWN,position_bos=POSITION_BOS,position_pad=POSITION_PAD,
            bpm_range=[MIN_BPM,MAX_BPM],tempo_transform="log2(bpm/120)",condition_sizes=[13,3,17,7],
            mode_codes=["major","natural-minor","unknown"],meter_denominators=[0,1,2,4,8,16,32])
    @classmethod
    def from_dict(cls, data):
        obj=cls()
        if data!=obj.to_dict():raise ValueError("Compound tokenizer schema mismatch")
        return obj
    @staticmethod
    def normalized_tempo(bpm):
        if type(bpm) is not int or not MIN_BPM<=bpm<=MAX_BPM:raise ValueError("BPM outside exact RTTTL range")
        return math.log2(bpm/120)
    def encode(self,song,conditions=None,positions=None):
        self.normalized_tempo(song.bpm)
        if not song.events:raise ValueError("Empty melody")
        if conditions is not None and not isinstance(conditions,Conditions):raise TypeError("Explicit Conditions required")
        if positions is not None and len(positions)!=len(song.events):raise ValueError("Position roster mismatch")
        previous=None;rows=[]
        for i,event in enumerate(song.events):
            pitch=PITCH_REST if event.pitch is None else event.pitch-MIN_PITCH
            interval=INTERVAL_REST if event.pitch is None else INTERVAL_UNKNOWN if previous is None else event.pitch-previous+47
            if event.pitch is not None:previous=event.pitch
            duration=DURATIONS.index(event.duration)*2+int(event.dotted)
            pos=POSITION_UNKNOWN if positions is None or positions[i] is None else positions[i]
            if type(pos) is not int or not 0<=pos<=POSITION_UNKNOWN:raise ValueError("Invalid or unknown rhythmic position")
            rows.append((pitch,interval,duration,pos))
        return CompoundSong(song.bpm,tuple(rows),conditions or Conditions())
    def decode(self,encoded,name="Compound"):
        self.normalized_tempo(encoded.bpm)
        previous=None;events=[]
        for pitch,interval,duration,position in encoded.rows:
            if any(type(v) is not int for v in (pitch,interval,duration,position)) or not 0<=pitch<=PITCH_REST or not 0<=duration<12 or not 0<=position<=POSITION_UNKNOWN:
                raise ValueError("Not a complete compound musical event")
            note=None if pitch==PITCH_REST else pitch+MIN_PITCH
            expected=INTERVAL_REST if note is None else INTERVAL_UNKNOWN if previous is None else note-previous+47
            if interval!=expected:raise ValueError("Inconsistent consumed-event interval")
            if note is not None:previous=note
            events.append(Event(note,DURATIONS[duration//2],bool(duration%2)))
        if not events:raise ValueError("Empty compound melody")
        return Song(name,encoded.bpm,tuple(events))

def tokenizer_for_version(version):
    """Explicit dispatch. V1 grammar and vocabulary remain byte-identical."""
    if version==1:
        from .tokenizer import EventTokenizer
        return EventTokenizer()
    if version==2:return CompoundTokenizer()
    raise ValueError("Unknown tokenizer version")
