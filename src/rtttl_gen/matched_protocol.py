"""Pure metadata identity for the matched heldout likelihood protocol."""
from .evaluation_protocol import digest
CONTEXT_EVENTS=127
PROTOCOL={
    "schema":"rtttl-matched-event-likelihood-v1",
    "events_per_window":CONTEXT_EVENTS,
    "window_policy":"nonoverlapping; reset history; supplied BPM; true final EOS only",
    "controls":"unknown; no inferencing from target; no augmentation",
    "denominator":"all original events; includes single true EOS per song",
    "normalizations":["raw-joint","legal-grammar-joint"],
    "v1_grammar":"pitch-rest-or-EOS at event boundary; duration-only after pitch",
    "compound_grammar":"stop, continuing pitch/rest, pitch-conditioned duration"
}
PROTOCOL_SHA256=digest(PROTOCOL)
