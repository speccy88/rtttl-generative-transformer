# Matched validation event likelihood (private, source only)

Native C versus D/E/F training objectives have different context and
probability factorizations. Their ordinary validation loss is not a fair
cross-representation comparison. The common teacher-forced protocol uses
nonoverlapping 127-event windows, supplies the same true BPM, leaves
controls unknown, resets first-sounding intervals at each window, and scores
each original event once and exactly one true final EOS per song. It does not
score supplied BPM or artificial window endings. Raw joint bits/event retains
V1 mass assigned to illegal vocabulary tokens; legal-conditioned joint
bits/event renormalizes event-boundary pitch/rest/EOS and duration strata.
Compound's factorized legal supports already define its raw joint probability.
The two measures must stay separate; neither is a subjective musical score.

`python scripts/evaluate_matched.py --arm C --plan` is metadata only.
Actual execution requires an independently reviewed eligible corpus and selected
best owned training-state artifact, exact receipt/checksum/state pins, and
sole native CUDA guard (no CPU fallback). The evaluator never opens final
test content, samples a melody or renders music. It writes only a new private
provisional scalar receipt. The external operator must separately prove actual
terminal cleanup, no watchdog breach and no swapout; the provisional does not
claim those facts. Proposed terminal schema in aggregate_matched.py is not
yet a live queue implementation.

`python scripts/aggregate_matched.py --input EXACT_PRIVATE_INDEX --sha256 PIN`
reads a JSON map of C,D,E,F entries, each with receipt, receipt_sha256,
terminal and terminal_sha256. Missing/invalid arms remain withheld. It reports
descriptive delta against C only at exact matched protocol/data/device/source,
events/endings/windows and selected training exposure. It does not imply equal
elapsed training time, nor significance across training seeds. Native loss,
training throughput, independent paired generation, editing, latency,
novelty/rights and final test confirmation remain separate gates.
No release selection or actual training evidence is created by this source.

## Real training-family gate

The configured minimum 100 refers to distinct genuine retained TRAINING
families, not the full corpus including validation and test. The pure
metadata gate checks unique retained identity and normalized IDs,
family-disjoint splits, exact real/synthetic record counts and total
independent family count against the verified manifest and stats. Extra
same-family tracks and synthetic exercises do not increase the threshold.
No test song content is opened. The native trainer additionally verifies
actual train/validation rows and rechecks the threshold.
