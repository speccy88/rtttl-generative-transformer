"""Strict bounded monophonic adapters for rights-reviewed local inputs only.

No downloads, no invocation of external programs. Reject unsupported notation
rather than simplify or invent music. All durations are exact rational beats.
"""
from __future__ import annotations
from fractions import Fraction
import io
import re
import struct
import stat
import zipfile
import xml.etree.ElementTree as ET
from .rtttl import Event, Song, DURATIONS, MIN_PITCH, MAX_PITCH, parse_rtttl

MAX_BYTES = 2_000_000
MAX_EVENTS = 4096
PITCH = {"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":11}
VALUES = {Fraction(4,d)*(Fraction(3,2) if dot else 1):(d,dot) for d in DURATIONS for dot in (False,True)}

class AdapterError(ValueError):
    pass

def need(ok, code):
    if not ok:
        raise AdapterError(code)

def event(pitch, beats):
    need(beats in VALUES, "duration_not_exactly_representable")
    d,dot=VALUES[beats]
    try: return Event(pitch,d,dot)
    except ValueError as ex: raise AdapterError("pitch_out_of_rtttl_range") from ex

def exact_rest_events(beats):
    """Preserve a documented silence exactly, never split a sounding note."""
    need(beats>0 and beats*16==int(beats*16),"duration_not_exactly_representable")
    values=sorted(VALUES,reverse=True);out=[]
    while beats:
        # Avoid a remainder of one sixteenth of a beat, which cannot be
        # written as a legal standalone RTTTL value. All larger multiples
        # of 1/16 are combinations of 1/8 (2 ticks) and 3/16 (3 ticks).
        value=next((v for v in values if v<=beats and beats-v!=Fraction(1,16)),None)
        need(value is not None,"duration_not_exactly_representable")
        out.append(event(None,value));beats-=value
        need(len(out)<=MAX_EVENTS,"event_count_out_of_bounds")
    return out

def finish(name, bpm, notes, meta):
    need(0 < len(notes) <= MAX_EVENTS, "event_count_out_of_bounds")
    need(any(e.pitch is not None for e in notes), "no_sounding_notes")
    try: return Song(name,int(bpm),tuple(notes)),meta
    except (ValueError,TypeError) as ex: raise AdapterError("tempo_out_of_rtttl_range") from ex

def tempo(values, fallback):
    actual=set(values)
    need(len(actual)<=1,"tempo_change")
    if actual:
        v=actual.pop();need(v.denominator==1,"fractional_bpm")
        return int(v),"source-explicit"
    need(type(fallback) is int and 25<=fallback<=900,"tempo_unknown")
    return fallback,"declared-playback-tempo"

def read_rtttl(raw, fallback):
    song=parse_rtttl(raw.decode("utf-8-sig"))
    need(not any("default_b" in w or "missing_b" in w for w in song.warnings),"tempo_unknown")
    # Explicit b is required on release intake: legacy default is not source BPM.
    need(re.search(r"(?:^|,)\s*b\s*=",raw.decode("utf-8-sig").rsplit(":",2)[1],re.I),"tempo_unknown")
    need(len(song.events)<=MAX_EVENTS,"event_count_out_of_bounds")
    need(any(e.pitch is not None for e in song.events),"no_sounding_notes")
    return song,{"meter":None,"key":None,"tempo_basis":"source-explicit","transformations":list(song.warnings),"extraction":"one-rtttl-record"}

def key_accidentals(key):
    # Explicit conventional signatures, no arbitrary mode inference.
    major={"Cb":-7,"Gb":-6,"Db":-5,"Ab":-4,"Eb":-3,"Bb":-2,"F":-1,"C":0,"G":1,"D":2,"A":3,"E":4,"B":5,"F#":6,"C#":7}
    minor={"Ab":-7,"Eb":-6,"Bb":-5,"F":-4,"C":-3,"G":-2,"D":-1,"A":0,"E":1,"B":2,"F#":3,"C#":4,"G#":5,"D#":6,"A#":7}
    m=re.fullmatch(r"([A-G][#b]?)(m|min|minor|maj|major)?",key)
    need(m is not None,"unsupported_key_signature")
    k,mode=m.groups();table=minor if mode in ("m","min","minor") else major
    need(k in table,"unsupported_key_signature");n=table[k]
    return {c:(1 if n>0 else -1) for c in ("FCGDAEB"[:n] if n>0 else "BEADGCF"[:-n])}

def read_abc(raw, fallback):
    text=raw.decode("utf-8-sig");lines=text.splitlines();headers={};body=[];started=False
    for line in lines:
        line=line.split("%",1)[0].strip()
        if not line:continue
        field=re.fullmatch(r"([A-Za-z]):\s*(.*)",line)
        if field:
            k,v=field.groups();need(not started and k in {"X","T","M","L","Q","K","C","R","S","B","O","Z","N"},"unsupported_abc_field")
            need(k not in headers or k in {"T","N"},"duplicate_abc_field")
            headers.setdefault(k,v)
            if k=="K":started=True
        else:
            need(started,"missing_abc_key");body.append(line)
    need(started and "X" in headers and "L" in headers,"missing_abc_header")
    sig=key_accidentals(headers["K"]);meter=headers.get("M")
    need(meter is None or re.fullmatch(r"\d+/\d+|C\|?|none",meter),"unsupported_meter")
    unit=Fraction(headers["L"])*4;need(unit>0,"bad_abc_unit")
    q=[]
    if "Q" in headers:
        match=re.fullmatch(r"(?:(\d+/\d+)\s*=\s*)?(\d+)",headers["Q"])
        need(match is not None,"unsupported_abc_tempo")
        q=[Fraction(match[2])*(4*Fraction(match[1]) if match[1] else 1)]
    bpm,basis=tempo(q,fallback)
    payload=" ".join(body)
    need(not re.search(r"[:\[\]<>\(\){}!~+\\]|[A-Za-z]:",payload),"unsupported_repeat_tuplet_chord_or_ornament")
    token=re.compile(r"\s+|\|\|?|([_=^]{0,2})([A-Ga-gzZ])([,']*)(\d+)?(?:(/+)\s*(\d+)?)?(-)?")
    notes=[];bar_acc={};pending=None;pos=0
    while pos<len(payload):
        m=token.match(payload,pos);need(m is not None,"unsupported_abc_token");pos=m.end()
        if m.group(2) is None:
            if "|" in m.group(0):bar_acc.clear()
            continue
        accidental,note,octaves,mult,slash,div,tie=m.groups()
        length=unit*int(mult or 1)
        if slash:
            need(div is None or len(slash)==1,"ambiguous_abc_duration")
            length/=int(div) if div else 2**len(slash)
        if note.lower()=="z":
            need(not accidental and not octaves and not tie,"invalid_abc_rest");pitch=None
        else:
            need(accidental in {"","=","^","^^","_","__"},"unsupported_accidental")
            letter=note.upper();octave=(5 if note.islower() else 4)+octaves.count("'")-octaves.count(",")
            key=(letter,octave);offset={"=":0,"^":1,"^^":2,"_":-1,"__":-2}
            if accidental:bar_acc[key]=offset[accidental]
            pitch=12*(octave+1)+PITCH[letter]+bar_acc.get(key,sig.get(letter,0))
        if pending:
            pp,pl=pending;need(pitch==pp and pitch is not None,"invalid_tie");length+=pl
        pending=(pitch,length) if tie else None
        if not tie:notes.append(event(pitch,length))
        need(len(notes)<=MAX_EVENTS,"event_count_out_of_bounds")
    need(pending is None,"unterminated_tie")
    return finish(headers.get("T","ABC"),bpm,notes,{"meter":meter,"key":headers["K"],"tempo_basis":basis,"transformations":["ties_merged_if_exact","bar_positions_not_in_rtttl"],"extraction":"strict-single-voice-abc"})

def xml_tree(raw):
    # The exact standard public MusicXML 4.0 declaration is a format marker,
    # not an instruction to resolve a DTD. Strip it only in the UTF-8 prolog;
    # never resolve a DTD or accept internal subsets/entities/alternate URLs.
    need(len(raw)<=MAX_BYTES and b"\x00" not in raw,"xml_dtd_or_size")
    raw.decode("utf-8-sig")
    declaration=b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">'
    if raw.count(declaration)==1:
        pos=raw.index(declaration)
        need(re.fullmatch(br'(?:\xef\xbb\xbf)?\s*(?:<\?xml[^<>]*\?>\s*)?',raw[:pos]) is not None,"xml_dtd_or_size")
        raw=raw[:pos]+raw[pos+len(declaration):]
    need(not re.search(br"<!\s*(DOCTYPE|ENTITY)",raw,re.I),"xml_dtd_or_size")
    root=ET.fromstring(raw)
    for i,e in enumerate(root.iter()):
        need(i<100_000,"xml_node_limit")
        e.tag=e.tag.rsplit("}",1)[-1]
    return root

def mxl_xml(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos=z.infolist();need(len(infos)<=32 and sum(i.file_size for i in infos)<=MAX_BYTES and all(not (i.flag_bits&1) and not stat.S_ISLNK(i.external_attr>>16) for i in infos),"mxl_archive_limit")
        names=[i.filename for i in infos]
        need(len(names)==len(set(names)) and all(not n.startswith("/") and "\\" not in n and ".." not in n.split("/") for n in names),"mxl_invalid_path")
        c=xml_tree(z.read("META-INF/container.xml"));files=c.findall(".//rootfile")
        need(len(files)==1,"ambiguous_mxl_root");path=files[0].get("full-path")
        need(path in names and path!="META-INF/container.xml","mxl_missing_root")
        return z.read(path)

def read_musicxml(raw, fallback, compressed=False):
    root=xml_tree(mxl_xml(raw) if compressed else raw)
    need(root.tag=="score-partwise","unsupported_musicxml_structure")
    parts=root.findall("part")
    if len(parts)!=1:
        # Explicit marked vocal/lead part only; no inferred highest pitch.
        ids=[p.get("id") for p in root.findall("./part-list/score-part") if re.search(r"\b(vocal|voice|melody|lead|soprano|alto|tenor|baritone|bass voice|contralto)\b",p.findtext("part-name") or "",re.I)]
        parts=[p for p in parts if p.get("id") in ids]
        need(len(parts)==1,"ambiguous_musicxml_part")
    part=parts[0];need(part.find(".//chord") is None,"polyphony_or_voice_navigation")
    for tag in ["repeat","ending","segno","coda","time-modification","transpose","ornaments"]:
        need(part.find(".//"+tag) is None,"unsupported_musicxml_"+tag)
    staves={n.text for n in part.findall(".//staff")};need(len(staves)<=1,"ambiguous_musicxml_staff")
    speeds=[]
    for el in part.findall(".//sound"):
        need(not any(k in el.attrib for k in ["dacapo","dalsegno","tocoda","fine"]),"unsupported_musicxml_navigation")
        if "tempo" in el.attrib:speeds.append(Fraction(el.attrib["tempo"]))
    for mt in part.findall(".//metronome"):
        need(mt.findtext("per-minute") is not None and mt.find("beat-unit-dot") is None,"unsupported_metronome")
        unit={"whole":4,"half":2,"quarter":1,"eighth":Fraction(1,2),"16th":Fraction(1,4)}.get(mt.findtext("beat-unit"))
        need(unit is not None,"unsupported_metronome");speeds.append(Fraction(mt.findtext("per-minute"))*unit)
    bpm,basis=tempo(speeds,fallback)
    notes=[];division=None;meters=set();keys=set();pending=None
    timeline=[];origin=Fraction(0);graces=0;sounds=0;navigation=0
    for measure in part.findall("measure"):
        cursor=Fraction(0);extent=Fraction(0)
        for n in measure:
            if n.tag=="attributes":
                if n.findtext("divisions") is not None:division=int(n.findtext("divisions"));need(1<=division<=100_000,"invalid_divisions")
                t=n.find("time")
                if t is not None:
                    need(t.findtext("beats") and t.findtext("beat-type"),"unsupported_meter")
                    meters.add(t.findtext("beats")+"/"+t.findtext("beat-type"))
                k=n.find("key")
                if k is not None:
                    need(k.findtext("fifths") is not None,"unsupported_key")
                    keys.add(k.findtext("fifths")+":"+str(k.findtext("mode") or "unknown"))
            elif n.tag in ("note","backup","forward"):
                grace=n.find("grace")
                if grace is not None:
                    # Only zero-duration, explicitly marked ornament; no
                    # steal-time/make-time semantics or ties may be ignored.
                    need(n.tag=="note" and n.find("duration") is None and set(grace.attrib)<= {"slash"} and n.find("pitch") is not None and n.find("tie") is None,"unsupported_musicxml_grace")
                    graces+=1;continue
                need(division and n.findtext("duration"),"missing_musicxml_duration")
                dur=Fraction(int(n.findtext("duration")),division);need(dur>0,"invalid_duration")
                if n.tag=="backup":
                    cursor-=dur;navigation+=1;need(cursor>=0,"invalid_musicxml_cursor");continue
                if n.tag=="forward":
                    cursor+=dur;navigation+=1;extent=max(extent,cursor);continue
                if n.find("rest") is None:
                    p=n.find("pitch");need(p is not None,"unpitched_musicxml")
                    step=p.findtext("step");octave=p.findtext("octave");alter=Fraction(p.findtext("alter") or 0)
                    need(step in PITCH and octave is not None and alter.denominator==1,"invalid_musicxml_pitch")
                    pitch=12*(int(octave)+1)+PITCH[step]+int(alter)
                    ties={t.get("type") for t in n.findall("tie")}
                    need(ties.issubset({"start","stop"}),"unsupported_tie")
                    timeline.append((origin+cursor,origin+cursor+dur,pitch,n.findtext("voice"),ties));sounds+=1
                    need(len(timeline)<=MAX_EVENTS,"event_count_out_of_bounds")
                else:need(n.find("tie") is None,"invalid_rest_tie")
                cursor+=dur;extent=max(extent,cursor)
        origin+=extent
    need(graces<=2 and graces*20<=sounds,"musicxml_grace_omission_cap")
    need(len(meters)<=1 and len(keys)<=1,"meter_or_key_change")
    # The entire explicitly identified lead must be monophonic. Voice labels
    # are never used to discard sounding notes merely to force acceptance.
    # Exact rests are derived from timeline gaps, including explicit rests and
    # forward cursor moves; overlapping sounding intervals always refuse.
    timeline.sort(key=lambda x:(x[0],x[1]))
    if navigation:need(all(x[3] is not None for x in timeline),"ambiguous_musicxml_voice")
    pos=Fraction(0);merged=0;rest_splits=0;silence=Fraction(0)
    for a,b,pitch,voice,ties in timeline:
        need(a>=pos,"polyphony_or_voice_navigation")
        if a>pos:
            need(pending is None,"invalid_tie");rests=exact_rest_events(a-pos);notes.extend(rests);rest_splits+=len(rests)-1;silence+=a-pos
        dur=b-a
        if "stop" in ties:
            need(pending is not None and pending[0]==pitch and pending[2]==voice and a==pos,"invalid_tie")
            dur+=pending[1];merged+=1
        else:need(pending is None,"unterminated_tie")
        if "start" in ties:pending=(pitch,dur,voice)
        else:pending=None;notes.append(event(pitch,dur))
        pos=b
    need(pending is None,"unterminated_tie")
    if origin>pos:
        rests=exact_rest_events(origin-pos);notes.extend(rests);rest_splits+=len(rests)-1;silence+=origin-pos
    return finish(root.findtext("./work/work-title") or root.findtext("movement-title") or "MusicXML",bpm,notes,{"meter":next(iter(meters),None),"key":next(iter(keys),None),"tempo_basis":basis,"transformations":["ties_merged_if_exact","measure_boundaries_not_in_rtttl","exact_cursor_silences","long_silences_split_exactly"],"rest_splits":rest_splits,"silence_beats":str(silence),"grace_ornaments_omitted":graces,"tie_merges":merged,"cursor_moves":navigation,"extraction":"explicit-monophonic-part"})

def vlq(raw,pos):
    value=0
    for _ in range(4):
        need(pos<len(raw),"truncated_midi");b=raw[pos];pos+=1;value=(value<<7)|(b&127)
        if not b&128:return value,pos
    raise AdapterError("invalid_midi_vlq")

def midi_codec_tempo(microseconds, fallback):
    values=set(microseconds)
    need(len(values)<=1,"tempo_change")
    if not values:return tempo([],fallback)+(None,)
    us=values.pop();need(type(us) is int and us>0,"invalid_midi_tempo")
    exact=Fraction(60_000_000,us)
    nearest=int(exact+Fraction(1,2))
    need(25<=nearest<=900 and int(Fraction(60_000_000,nearest)+Fraction(1,2))==us,"fractional_bpm")
    basis="source-explicit" if exact.denominator==1 else "source-midi-integer-bpm-roundtrip"
    return nearest,basis,us

def uniform_octave_offset(pitches):
    need(bool(pitches) and all(type(p) is int and 0<=p<=127 for p in pitches),"invalid_midi_pitch")
    options=sorted(range(-120,121,12),key=lambda n:(abs(n),n))
    offset=next((x for x in options if min(pitches)+x>=MIN_PITCH and max(pitches)+x<=MAX_PITCH),None)
    need(offset is not None,"pitch_out_of_rtttl_range")
    return offset

def read_midi(raw,fallback):
    need(len(raw)>=14 and raw[:8]==b"MThd\x00\x00\x00\x06","unsupported_midi_header")
    fmt,num,ppq=struct.unpack(">HHH",raw[8:14]);need(fmt in (0,1) and 1<=num<=32 and 0<ppq<32768,"unsupported_midi_format")
    pos=14;tracks=[];tempos=[];meters=set();keys=set();gain_initializations=0;gain_reassertions=0
    for _ in range(num):
        need(pos+8<=len(raw) and raw[pos:pos+4]==b"MTrk","invalid_midi_track")
        size=struct.unpack(">I",raw[pos+4:pos+8])[0];pos+=8;need(pos+size<=len(raw),"truncated_midi_track")
        track=raw[pos:pos+size];pos+=size;i=0;tick=0;running=None;active=None;notes=[];channels=set();ended=False;gain_initialized=set();started_channels=set()
        while i<len(track):
            delta,i=vlq(track,i);tick+=delta;need(tick<100_000_000 and i<len(track),"midi_tick_limit")
            status=track[i]
            if status>=128:i+=1;running=status if status<240 else None
            else:need(running is not None,"invalid_running_status");status=running
            if status==255:
                need(i<len(track),"truncated_meta");kind=track[i];i+=1;n,i=vlq(track,i);need(i+n<=len(track),"truncated_meta");v=track[i:i+n];i+=n
                if kind==47:need(n==0 and i==len(track),"invalid_track_end");ended=True;break
                if kind==81:need(n==3 and int.from_bytes(v,"big")>0,"invalid_midi_tempo");tempos.append(int.from_bytes(v,"big"))
                if kind==88:need(n==4 and v[1]<=7,"invalid_midi_meter");meters.add(f"{v[0]}/{2**v[1]}")
                if kind==89:need(n==2 and v[1] in (0,1),"invalid_midi_key");keys.add(f"{int.from_bytes(v[:1],'big',signed=True)}:{'minor' if v[1] else 'major'}")
            else:
                need(status<240,"unsupported_midi_system_event")
                command=status&240;channel=status&15;n=1 if command in (192,208) else 2
                need(i+n<=len(track) and all(v<128 for v in track[i:i+n]),"invalid_midi_data");v=track[i:i+n];i+=n
                if command in (128,144):
                    need(channel!=9,"percussion_not_melody");channels.add(channel)
                    if command==144 and v[1]>0:
                        started_channels.add(channel)
                        need(active is None,"polyphonic_midi");active=(v[0],tick,channel)
                    else:
                        need(active and active[0]==v[0] and active[2]==channel and tick>active[1],"invalid_midi_note_off")
                        notes.append((active[1],tick,active[0]));active=None
                        need(len(notes)<=MAX_EVENTS,"event_count_out_of_bounds")
                elif command==176 and v[0]==7 and v[1]==100:
                    # Only explicitly established constant gain. A later
                    # identical value is idempotent, not a dynamic expression.
                    if channel not in gain_initialized:
                        need(tick==0 and channel not in started_channels,"unsupported_midi_sustain_or_bend")
                        gain_initialized.add(channel);gain_initializations+=1
                    else:gain_reassertions+=1
                elif command in (176,224):raise AdapterError("unsupported_midi_sustain_or_bend")
        need(ended and active is None and len(channels)<=1,"incomplete_or_multichannel_midi")
        need(gain_initialized.issubset(channels),"unsupported_midi_sustain_or_bend")
        if notes:tracks.append((notes,tick))
    need(pos==len(raw) and len(tracks)==1,"ambiguous_midi_tracks")
    need(len(meters)<=1 and len(keys)<=1,"meter_or_key_change")
    bpm,basis,us=midi_codec_tempo(tempos,fallback);notes=[];previous=0
    sequence,end=tracks[0];offset=uniform_octave_offset([p for _,_,p in sequence])
    for start,stop,pitch in sequence:
        if start>previous:notes.append(event(None,Fraction(start-previous,ppq)))
        notes.append(event(pitch+offset,Fraction(stop-start,ppq)));previous=stop
    if end>previous:notes.append(event(None,Fraction(end-previous,ppq)))
    return finish("MIDI",bpm,notes,{"meter":next(iter(meters),None),"key":next(iter(keys),None),"tempo_basis":basis,"transformations":["midi_ticks_exact","gaps_as_exact_rests","uniform_octave_displacement_only","midi_tempo_microseconds_roundtrip"],"source_tempo_microseconds_per_quarter":us,"source_to_rtttl_pitch_offset":offset,"source_pitch_min":min(p for _,_,p in sequence),"source_pitch_max":max(p for _,_,p in sequence),"constant_gain_cc7_value":100 if gain_initializations else None,"constant_gain_initializations":gain_initializations,"constant_gain_reassertions":gain_reassertions,"absolute_gain_not_representable":bool(gain_initializations),"extraction":"single-note-track"})

def adapt(raw, format, fallback_bpm=None):
    need(isinstance(raw,bytes) and 0<len(raw)<=MAX_BYTES,"input_size_limit")
    try:
        if format=="rtttl":return read_rtttl(raw,fallback_bpm)
        if format=="abc":return read_abc(raw,fallback_bpm)
        if format in {"musicxml","mxl"}:return read_musicxml(raw,fallback_bpm,format=="mxl")
        if format=="midi":return read_midi(raw,fallback_bpm)
        raise AdapterError("unsupported_format")
    except AdapterError:raise
    except (ValueError,KeyError,TypeError,ArithmeticError,UnicodeError,ET.ParseError,zipfile.BadZipFile,RuntimeError,struct.error) as ex:
        raise AdapterError("invalid_or_unrepresentable_input") from ex
