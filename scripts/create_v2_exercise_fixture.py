#!/usr/bin/env python3
"""Generate original technical exercises for ingestion smoke tests only.

No source melodies, no outside music model, no claim of distinct musical
works or release-quality training. All output is private, never tracked.
"""
from pathlib import Path
import argparse,os,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rtttl_gen.rtttl import Event,Song,encode_rtttl
from rtttl_gen.v2_ingest import SCHEMA,canonical,digest,prepare_release
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",required=True);a=p.parse_args()
    root=Path(a.output);root.mkdir(mode=0o700,parents=False);inputs=root/"inputs";inputs.mkdir(mode=0o700)
    rows=[]
    # Basic drills of register, rhythm, rests and articulation. Variants are
    # tagged with their common template family, never independent tune counts.
    templates=[
        ((0,1,2,3,4,3,2,1),(8,8,8,8,8,8,8,8)),
        ((0,4,7,4,0,7,4,0),(4,8,8,4,8,8,4,2)),
        ((0,None,2,None,5,None,9,0),(8,8,4,8,8,4,8,2)),
        ((0,6,1,7,2,8,3,9),(16,16,8,16,16,8,4,2)),
    ]
    for group,(pitches,durations) in enumerate(templates):
        for shift in (0,2,4):
            ident=f"exercise-{group}-{shift}"
            song=Song("Drill",120,tuple(Event(None if x is None else 64+x+shift,d) for x,d in zip(pitches,durations)))
            raw=encode_rtttl(song).encode();path=ident+".rtttl"
            fd=os.open(inputs/path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            with os.fdopen(fd,"wb") as f:f.write(raw)
            rows.append(dict(id=ident,source_id="original-exercise-fixture",source_url=None,source_revision="technical-exercise-fixture-v1",edition_title=None,edition_year=None,edition_locator=None,composition_evidence="project-authored elementary technical exercise",edition_evidence="no external score used",transcription_evidence="direct symbolic construction",distribution_evidence="private fixture only; no copyrighted material",authorization_ref="owner V2 fixture request",rights_basis="original-project-exercise",decision="approved",path=path,sha256=digest(raw),bytes=len(raw),format="rtttl",fallback_bpm=None,family_hint=f"technical-template-{group}",locked_split="train",style=None,confidence="verified",synthetic=True))
    review=canonical(dict(schema=SCHEMA,records=rows,source_disjoint_test_ids=[],reviewed_at="2026-12-26",reviewer="project technical fixture"))
    path=root/"review.json";fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"wb") as f:f.write(review)
    summary=prepare_release(path,digest(review),inputs,root/"processed",fixture_only=True)
    import json;print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
