"""Private scalar-only compound evaluation. No candidate notation/audio output."""
from __future__ import annotations
import time
from .evaluation_protocol import CONTROLS,digest,prompts,protocol_sha,summarize
from .compound_tokenizer import CompoundTokenizer,Conditions
from .evaluation import validate_song,degeneracy_flags,repetition_statistics
from .novelty_gate import novelty_gate

ADAPTER="rtttl-compound-fixed-factorized-v1"
def identity(phase,sampler,suite="fixed"):
    if phase not in ("validation","confirmation") or suite!="fixed" or sampler not in CONTROLS:
        raise ValueError("Only fixed controlled prompts are supported; no studio/shipped equivalence")
    roster=prompts(phase,suite)
    return dict(adapter=ADAPTER,protocol_sha256=protocol_sha(),phase=phase,suite=suite,sampler=sampler,
        roster_sha256=digest(roster),settings=CONTROLS[sampler],sampling_semantics="independent stop then pitch then selected-pitch duration; temperature/truncation applied per head; shared repetition filter",
        comparable_as_same_sampler=False,rendered=False)

def sample_settings(item,sampler):
    c=CONTROLS[sampler]
    return dict(bpm=item["settings"]["bpm"],min_events=item["settings"]["min_events"],max_events=item["settings"]["max_events"],seed=item["seed"],conditions=Conditions(),
        temperature=c["temperature"],top_k=c["top_k"],top_p=c["top_p"],comparison_repetition={k:c[k] for k in ("repetition_penalty","repetition_window","max_pitch_run","max_motif_repeats","max_motif_length")})

def evaluate_attempt(item,*,identity,arm,source_commit,artifact_sha256,selection_seal_sha256,sample,screen):
    """Only scalar observations cross this boundary; raw candidate remains local.

    Infrastructure errors are unmeasured and stop the outer roster. A known
    exact or suspicious reference hit is recorded and withheld, never rendered.
    """
    started=time.monotonic()
    row=dict(id=item["id"],seed=item["seed"],identity_sha256=digest(identity),source_commit=source_commit,artifact_sha256=artifact_sha256,
        selection_seal_sha256=selection_seal_sha256,protocol_sha256=identity["protocol_sha256"],suite=identity["suite"],sampler=identity["sampler"],arm_id=arm,adapter=identity["adapter"],
        status="infrastructure_failure",valid=None,timed_out=None,degenerate=None,forced_eos=None,exact_training_match=None,
        novelty_status="unmeasured",candidate_withheld=True,rendered=False)
    try:
        encoded,diag=sample(**sample_settings(item,identity["sampler"]))
        if not isinstance(diag,dict) or type(diag.get("forced_eos")) is not bool or type(diag.get("generated_events")) is not int or not all(type(diag.get(k)) is int and diag[k]>=0 for k in ("penalty_steps","pitch_run_blocks","motif_blocks")):
            raise ValueError("Invalid sampler diagnostic receipt")
        row["forced_eos"]=diag["forced_eos"]
        try:song=CompoundTokenizer().decode(encoded)
        except (ValueError,TypeError,AttributeError):
            row.update(status="measured",valid=False,timed_out=False,degenerate=None);return row
        valid,_,_=validate_song(song)
        if not valid or song.bpm!=item["settings"]["bpm"] or not item["settings"]["min_events"]<=len(song.events)<=item["settings"]["max_events"] or len(song.events)!=diag["generated_events"]:
            row.update(status="measured",valid=False,timed_out=False,degenerate=None);return row
        row.update(status="measured",valid=True,timed_out=False,degenerate=bool(degeneracy_flags(song,item["settings"]["min_events"])),
            event_count=len(song.events),repetition=repetition_statistics(song),
            repetition_interventions={k:diag[k] for k in ("penalty_steps","pitch_run_blocks","motif_blocks")})
        try:
            n=screen(song)
            if not isinstance(n,dict) or n.get("complete") is not True or n.get("reference_scope")!="own-training" or n.get("own_model_artifact_sha256")!=artifact_sha256 or any(type(n.get(k)) is not bool for k in ("exact_event_match","suspicious_near_match")):
                raise ValueError("Exact own training screen unavailable")
            allowed={"schema","reference_sha256","reference_scope","own_model_artifact_sha256","reference_rows","reference_events","candidate_event_sha256","novel_events","excluded_prefix_events","exact_event_match","transposition_or_uniform_rhythm_match","max_weighted_transition_jaccard","longest_contiguous_transition_overlap","overlap_fraction_of_novel_transitions","suspicious_near_match","complete","metric"}
            if set(n)!=allowed:raise ValueError("Unexpected novelty receipt fields")
            row.update(novelty=n,exact_training_match=n["exact_event_match"],novelty_status="withheld-suspicious" if n["suspicious_near_match"] or n["exact_event_match"] else "known-reference-screened")
        except (ValueError,OSError,TypeError):
            row["novelty_status"]="reference-unavailable-or-bound-exceeded"
        return row
    except Exception:
        row.update(status="infrastructure_failure",valid=None,timed_out=None,degenerate=None,forced_eos=None)
        return row
    finally:
        row["elapsed_seconds"]=time.monotonic()-started

def summarize_attempts(rows,roster,own,artifact_sha):
    return dict(quality=summarize(rows,roster),novelty=novelty_gate(rows,[p["id"] for p in roster],own,artifact_sha),
        fully_measured=all(r["status"]=="measured" for r in rows) and len(rows)==len(roster),
        all_candidates_withheld=True,release_authorized=False)
