import json,sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_final_plan_no_final_test_or_dispatch(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from prepare_final_qualification import plan
    from rtttl_gen.evaluation_protocol import digest,protocol_sha
    r=plan()
    assert r["status"]=="blocked" and len(r["confirmation_jobs"])==7 and not r["selection_seal_issued"]
    assert all(j["status"]=="blocked" and j["paired_prompt_count"]==1080 for j in r["confirmation_jobs"])
    assert next(j for j in r["confirmation_jobs"] if j["suite"]=="shipped")["attempts_per_arm"]==4320
    # Metadata-only fixture; not a real validation result.
    chk={"train.jsonl":"a"*64,"val.jsonl":"b"*64,"test.jsonl":"c"*64}
    rows={a:dict(checksums_sha256="d"*64,train_sha256="a"*64,validation_sha256="b"*64,artifact_sha256="e"*64,run_sha256="f"*64) for a in "CDEF"}
    summary=dict(schema="rtttl-matched-private-comparison-v1",complete=True,arms=rows,comparisons={a:{"matched_evaluation_scope":True} for a in "DEF"})
    choice=dict(schema="rtttl-validation-review-choice-v1",arm="D",artifact_sha256="e"*64,run_sha256="f"*64,validation_summary_sha256=digest(summary),checksums_sha256="d"*64,protocol_sha256=protocol_sha(),rule="independently-reviewed-validation-only-before-final")
    r=plan(checksums=chk,checksums_sha256="d"*64,summary=summary,selection=choice,selection_sha256="0"*64)
    assert r["selection_metadata"]["unopened_test_sha256"]=="c"*64
    assert not r["final_test_opened"] and not r["release_authorized"] and not r["actual_dispatch"] and not r["selection_seal_issued"]
    assert plan(checksums=chk,checksums_sha256="d"*64,summary=summary,selection={**choice,"artifact_sha256":"1"*64},selection_sha256="0"*64)["selection_metadata"] is None
    cli=subprocess.run([sys.executable,"-B",str(ROOT/"scripts/prepare_final_qualification.py"),"--plan"],capture_output=True,text=True,check=True)
    assert json.loads(cli.stdout)["status"]=="blocked"
