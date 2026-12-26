# Private novelty gate: limited reference evidence, not originality guarantee

Only independently reviewed, rights-eligible **local** references may be
used. The helper never fetches protected music, builds an external protected
comparison corpus, reconstructs missing material, or outputs notes, source
titles, nearest-reference identities or audio. Reference hash/provenance alone
does not establish legal clearance. Low similarity to a known corpus cannot
rule out recognizable external protected melody; V1 original training
membership remains unknown unless independently verified. Do not render,
share or publish recognizable protected output. Actual original candidate
review remains mandatory before any promotion.

`novelty_gate.common_reference` checks the exact approved release-corpus
checksums pin and release-eligibility/fixture/leakage flags and reads only the
train reference. It never opens held-out test music. The stream checks SHA
on a held descriptor before and after exhaustive no-candidate-cap scan,
enforces rows/events/file bounds, and fails closed instead of reporting zero
when incomplete. Each private sample's generated *suffix* is scored separately
from exact supplied prefix. The result includes full event match (ignoring
BPM/title), global transposition/uniform rhythmic-scale invariant match,
maximum bounded weighted joint/pitch/rhythm transition-3gram Jaccard, and
exact longest contiguous run of the defined local interval/rest + duration
ratio transition tokens (first START transition omitted). The last operation
uses suffix automaton and exhaustive streaming reference scan. This
particular metric can undercount e.g. across rest boundaries or rearrangements;
it is not exact musical plagiarism detection. Bounds are explicit, and
reference scans may be expensive on large corpora.

A suspicious result is exact or transposition/rhythm invariant, similarity
>=.90, or >=12 contiguous transitions covering >=50% of novel transition
tokens. This intentionally withholds uncertain near matches; it does not
automatically infer protected status from similarities. Exact training
copies and all unresolved near matches block novelty gate. No automatic
clearance or relaxation. Human review must distinguish independently
created generic motifs and other cases without reproducing protected music.
Current implementation remains conservative if ambiguity persists.

`evaluate_protocol.py --novelty-checksums-sha256 EXACT_APPROVED_SHA` can
record separate common-reference evidence for actual authorized evaluation.
That never implies training membership. Exact own-training reference binding
in `bind_owned_best_checkpoint` verifies a private selected best owned
training state file SHA, run receipt SHA, exact corpus and selected pointer,
without loading its pickle. This binding covers **that exact checkpoint only**;
a browser ONNX/inference export requires separate verified artifact lineage
and actual release-export evaluation. Existing unknown V1 lineage cannot pass
own-training novelty. No legacy data is inferred or fetched to fill gaps.

`verify_novelty_gate.py` checks a sealed final confirmation attempt roster,
exact source/model/seal/protocol and same own-reference identity per complete
attempt. A missing field, duplicate/missing case, invalid sample, exact
match, unresolved near or own-reference uncertainty blocks it. Only private
sanitized receipts are accepted. The actual V2/owned checkpoint attempt
producer and new release-export adapter must be qualified separately before
it can evaluate a genuine final bundle. Passing this one necessary novelty
criterion never sets release_authorized=true. Unit tests use only original
numeric synthetic fixtures and fabricated test metadata clearly limited to
testing receipt logic, not a real corpus or score.
