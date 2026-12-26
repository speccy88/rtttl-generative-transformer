from pathlib import Path
import io
import json
import struct
import zipfile
import pytest
from rtttl_gen.v2_adapters import adapt,AdapterError
from rtttl_gen.v2_ingest import SCHEMA,canonical,digest,eligibility,prepare_release,families_with_excerpts
from rtttl_gen.rtttl import Event,Song

ABC=b"X:1\nT:Technical exercise\nM:4/4\nL:1/8\nQ:1/4=120\nK:C\nC D E2 z2 ^F G | F2 E2 D2 C2 |\n"
XML=b"""<score-partwise><part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><key><fifths>0</fifths><mode>major</mode></key></attributes><direction><sound tempo="120"/></direction><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note><note><rest/><duration>2</duration></note><note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>6</duration></note></measure></part></score-partwise>"""
def midi(track):
    return b"MThd"+struct.pack(">IHHH",6,0,1,96)+b"MTrk"+struct.pack(">I",len(track))+track
MIDI=midi(bytes.fromhex("00ff510307a120 00903c40 60803c40 30904240 60804240 00ff2f00"))
def test_adapters_exact_roundtrip():
    a,m=adapt(ABC,"abc");assert a.bpm==120 and m["meter"]=="4/4" and [e.pitch for e in a.events][:6]==[60,62,64,None,66,67]
    x,m=adapt(XML,"musicxml");assert x.events==(Event(60,4),Event(None,8),Event(66,4,True))
    y,_=adapt(MIDI,"midi");assert y.events==(Event(60,4),Event(None,8),Event(66,4))
    z=io.BytesIO()
    with zipfile.ZipFile(z,"w") as f:
        f.writestr("META-INF/container.xml",'<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        f.writestr("score.xml",XML)
    assert adapt(z.getvalue(),"mxl")[0].events==x.events
    assert adapt(b"EX:d=4,o=4,b=120:c,p,8f#,4g.","rtttl")[0].events[1].pitch is None

@pytest.mark.parametrize("raw,fmt",[
    (ABC.replace(b"C D",b"[CE] D"),"abc"),(ABC.replace(b"C D",b"|: C D"),"abc"),
    (ABC.replace(b"C D",b"(3C D"),"abc"),(ABC.replace(b"Q:1/4=120\n",b""),"abc"),
    (XML.replace(b"<note>",b"<note><chord/>",1),"musicxml"),
    (b"<!DOCTYPE score-partwise [<!ENTITY x 'bad'>]>"+XML,"musicxml"),
    (XML.replace(b'<sound tempo="120"/>',b'<sound tempo="120"/><sound tempo="130"/>'),"musicxml"),
    (MIDI[:-1],"midi"),(midi(bytes.fromhex("00903c40 00904040 60803c40 00804040 00ff2f00")),"midi"),
    (b"EX:d=4,o=4:c,d,e","rtttl"),(b"x"*2_000_001,"rtttl"),
])
def test_reject_ambiguous(raw,fmt):
    with pytest.raises(AdapterError):adapt(raw,fmt)

def record(tmp,id,raw,*,source="test-source",synthetic=False,lock=None,hint=None,decision="approved"):
    (tmp/(id+".rtttl")).write_bytes(raw)
    return {"id":id,"source_id":source,"source_url":"https://example.invalid/fictional-test-score","source_revision":"fixture-v1","edition_title":"Fictional test metadata, not real clearance","edition_year":None if synthetic else 1900,"edition_locator":"fixture page 1","composition_evidence":"synthetic test evidence","edition_evidence":"synthetic test evidence","transcription_evidence":"synthetic test evidence","distribution_evidence":"synthetic test evidence","authorization_ref":"unit-test-not-real-authorization","rights_basis":"original-project-exercise" if synthetic else "public-domain-historical-edition","decision":decision,"path":id+".rtttl","sha256":digest(raw),"bytes":len(raw),"format":"rtttl","fallback_bpm":None,"family_hint":hint,"locked_split":lock,"style":None,"confidence":"verified","synthetic":synthetic}

def manifest(tmp,records,holdout=()):
    p=tmp/"review.json";p.write_bytes(canonical({"schema":SCHEMA,"records":records,"source_disjoint_test_ids":list(holdout),"reviewed_at":"2026-12-26","reviewer":"test-only"}));return p,digest(p.read_bytes())

def test_gate_never_reads_refused_and_exact_digest(tmp_path):
    tmp=tmp_path
    a=record(tmp,"fixture",b"EX:d=4,o=4,b=120:c,8f#,p,g,2a",synthetic=True)
    denied=record(tmp,"denied",b"EX:d=4,o=4,b=120:c,g",decision="pending")
    (tmp/denied["path"]).unlink()
    modern={**denied,"decision":"approved","edition_year":2020}
    assert eligibility(modern)=="historical_edition_not_verified_95_years"
    p,h=manifest(tmp,[a,denied])
    with pytest.raises(ValueError,match="digest"):prepare_release(p,"0"*64,tmp,tmp/"bad",fixture_only=True)
    out=tmp/"out";result=prepare_release(p,h,tmp,out,fixture_only=True)
    assert result["fixture_only"] and not result["release_dataset_eligible"] and result["independent_real_families"]==0
    audit=[json.loads(l) for l in (out/"audit.jsonl").read_text().splitlines()]
    assert audit[0]["reason"]=="not_reviewed_for_release"
    with pytest.raises(FileExistsError):prepare_release(p,h,tmp,out,fixture_only=True)

def test_locked_bridge_and_synthetic_cap(tmp_path):
    a=record(tmp_path,"a",b"EX:d=4,o=4,b=120:c,8f#,p,g,2a",lock="train",hint="bridge")
    b=record(tmp_path,"b",b"EX:d=4,o=4,b=120:d,8g#,p,a,2b",lock="test",hint="bridge")
    c=record(tmp_path,"c",b"EX:d=4,o=4,b=120:e,8c#,8c,8a,p,2f",lock="train")
    d=record(tmp_path,"d",b"EX:d=4,o=4,b=120:g,8d,8f,8b,8c#,e",lock="validation")
    e=record(tmp_path,"e",b"EX:d=4,o=4,b=120:b,8d#,p,8g,8p,2c",lock="test")
    s=record(tmp_path,"synthetic",b"EX:d=4,o=4,b=120:c#,8c#,8d,p,8d#,2f#",synthetic=True)
    p,h=manifest(tmp_path,[a,b,c,d,e,s]);out=tmp_path/"out"
    r=prepare_release(p,h,tmp_path,out)
    assert r["independent_real_families"]==3 and r["synthetic_events"]==0
    mapping=[json.loads(l) for l in (out/"manifest.jsonl").read_text().splitlines()]
    assert {x["id"] for x in mapping if x["status"]=="quarantined"}=={"a","b","synthetic"}
    assert r["sources"]["test-source"]["unique_melodies"]==3
    assert (out/"train.jsonl").stat().st_size>0

def test_long_containment_and_source_disjoint_bridge(tmp_path):
    # Designed technical test pattern, not an existing tune. 20-event excerpt
    # of 50-event sequence has low whole-song length ratio, should still join.
    ev=tuple(Event(60+(i*i+3*i)%17,[4,8,16][i%3]) for i in range(50))
    a=Song("exercise",120,ev);b=Song("fragment",120,ev[15:35])
    f,rep=families_with_excerpts([a,b],[{"family_hint":None},{"family_hint":None}]);assert f[0]==f[1]
    x=record(tmp_path,"a",b"EX:d=4,o=4,b=120:c,8f#,p,g,2a",source="held",hint="same")
    y=record(tmp_path,"b",b"EX:d=4,o=4,b=120:d,8g#,p,a,2b",source="other",hint="same")
    z=record(tmp_path,"c",b"EX:d=4,o=4,b=120:e,8c#,8c,8a,p,2f",synthetic=True)
    p,h=manifest(tmp_path,[x,y,z],["held"]);out=tmp_path/"out"
    r=prepare_release(p,h,tmp_path,out,fixture_only=True);assert r["independent_real_families"]==0
    assert "cross_source_holdout_bridge" in (out/"manifest.jsonl").read_text()

def test_literal_musicxml_4_dtd_is_removed_never_resolved():
    declaration=b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">'
    assert adapt(b'<?xml version="1.0" encoding="UTF-8"?>\n'+declaration+b'\n'+XML,"musicxml")[0]==adapt(XML,"musicxml")[0]
    for raw in (declaration+declaration+XML, declaration.replace(b'www.musicxml.org',b'example.invalid')+XML, declaration[:-1]+b' [<!ENTITY x "a">]>'+XML, XML+declaration, (declaration+XML).decode().encode("utf-16")):
        with pytest.raises(AdapterError):adapt(raw,"musicxml")

def test_musicxml_cursor_nonoverlap_and_grace():
    # Original technical fixture: second written voice is only rests.
    score=lambda body: b'<score-partwise><part-list><score-part id="P1"><part-name>Mezzo-soprano</part-name></score-part></part-list><part id="P1"><measure><attributes><divisions>4</divisions></attributes><direction><sound tempo="100"/></direction>'+body+b'</measure></part></score-partwise>'
    note=b'<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>'
    rest=b'<note><rest/><duration>4</duration><voice>2</voice></note>'
    backup=b'<backup><duration>4</duration></backup>'
    y,m=adapt(score(note+backup+rest+b'<forward><duration>4</duration></forward>'),"musicxml")
    assert y.events==(Event(60,4),Event(None,4)) and m["cursor_moves"]==2
    with pytest.raises(AdapterError,match="polyphony"):adapt(score(note+backup+note.replace(b'>1<',b'>2<')),"musicxml")
    with pytest.raises(AdapterError,match="invalid_musicxml_cursor"):adapt(score(backup+note),"musicxml")
    with pytest.raises(AdapterError,match="ambiguous_musicxml_voice"):adapt(score(note.replace(b'<voice>1</voice>',b'')+backup+rest),"musicxml")
    grace=b'<note><grace slash="yes"/><pitch><step>D</step><octave>4</octave></pitch></note>'
    y,m=adapt(score(grace+note*20),"musicxml")
    assert len(y.events)==20 and m["grace_ornaments_omitted"]==1
    with pytest.raises(AdapterError,match="grace_omission_cap"):adapt(score(grace*3+note*60),"musicxml")
    with pytest.raises(AdapterError,match="unsupported_musicxml_grace"):adapt(score(grace.replace(b'slash="yes"',b'steal-time-following="10"')+note*20),"musicxml")
    with pytest.raises(AdapterError,match="unsupported_musicxml_repeat"):adapt(score(note+b'<barline><repeat direction="backward"/></barline>'),"musicxml")
    a=note.replace(b'</note>',b'<tie type="start"/></note>')
    b=note.replace(b'</note>',b'<tie type="stop"/></note>')
    y,m=adapt(score(a+b),"musicxml")
    assert y.events==(Event(60,2),) and m["tie_merges"]==1

def test_exact_rest_decomposition_without_sounding_retrigger():
    from fractions import Fraction
    from rtttl_gen.v2_adapters import exact_rest_events,event
    from rtttl_gen.rtttl import encode_rtttl,parse_rtttl
    for t in (Fraction(9),Fraction(35,16),Fraction(97,16),Fraction(3,16),Fraction(1,8)):
        rs=exact_rest_events(t)
        assert all(x.pitch is None for x in rs)
        assert sum(Fraction(4,x.duration)*(Fraction(3,2) if x.dotted else 1) for x in rs)==t
        song=Song("original exercise",120,tuple(rs)+(Event(60,4),))
        assert parse_rtttl(encode_rtttl(song)).events==song.events
    for t in (Fraction(1,16),Fraction(1,3),Fraction(0)):
        with pytest.raises(AdapterError):exact_rest_events(t)
    with pytest.raises(AdapterError):event(60,Fraction(9))

def test_midi_codec_only_roundtrip_and_uniform_octave():
    from rtttl_gen.v2_adapters import midi_codec_tempo,uniform_octave_offset
    assert midi_codec_tempo([428571],None)==(140,"source-midi-integer-bpm-roundtrip",428571)
    assert midi_codec_tempo([500000],None)==(120,"source-explicit",500000)
    assert midi_codec_tempo([],100)==(100,"declared-playback-tempo",None)
    for bad in ([428570],[428571,500000],[0]):
        with pytest.raises(AdapterError):midi_codec_tempo(bad,None)
    assert uniform_octave_offset([48,50,55])==12
    assert uniform_octave_offset([60,66,71])==0
    with pytest.raises(AdapterError):uniform_octave_offset([0,127])
    m=midi(bytes.fromhex("00ff5103068a1b 00903040 60803040 00903740 60803740 00ff2f00"))
    s,meta=adapt(m,"midi")
    assert (s.bpm,meta["source_to_rtttl_pitch_offset"],meta["source_tempo_microseconds_per_quarter"])==(140,12,428571)
    assert [x.pitch for x in s.events]==[60,67] and all(x.duration==4 for x in s.events)
    for msg in ("00b04000","00e00040"):
        bad=midi(bytes.fromhex("00ff510307a120 "+msg+" 00903c40 60803c40 00ff2f00"))
        with pytest.raises(AdapterError,match="unsupported_midi_sustain_or_bend"):adapt(bad,"midi")

def test_midi_only_constant_initialized_channel_gain():
    base="00ff510307a120 "
    m=midi(bytes.fromhex(base+"00b00764 00b00764 00903c40 30b00764 30803c40 00ff2f00"))
    s,meta=adapt(m,"midi")
    assert s.events==(Event(60,4),) and meta["constant_gain_cc7_value"]==100 and meta["constant_gain_initializations"]==1 and meta["constant_gain_reassertions"]==2 and meta["absolute_gain_not_representable"]
    for seq in ("00903c40 00b00764 60803c40", "00903c40 30b00764 30803c40", "00b00764 00903c40 30b00763 30803c40", "00b10764 00903c40 60803c40", "00b00763 00903c40 60803c40", "00b00764 00b04000 00903c40 60803c40", "00b00764 00e00040 00903c40 60803c40"):
        with pytest.raises(AdapterError,match="unsupported_midi_sustain_or_bend"):adapt(midi(bytes.fromhex(base+seq+" 00ff2f00")),"midi")
