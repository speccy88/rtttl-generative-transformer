# V2 evaluation protocol (frozen source candidate, not new results)

The actual deployed model manifest was retrieved from the existing Pages URL.
See `configs/v1-production-baseline.json` for exact source tree, successful
Pages workflow, HF URL/revision, model/tokenizer/source weights pins, and locked
runtime. Keep this Git commit and immutable HF paths available for rollback.
The historical earlier 3.8397 test perplexity is **not** a new measurement of
these weights. The historical MPS checkpoint byte hash differs from exported
safetensors; verify tensor equivalence and original dataset before reproducing.

```sh
python scripts/evaluate_protocol.py --phase historical --suite fixed --sampler fixed --plan
python scripts/evaluate_protocol.py --phase historical --suite fixed --sampler guarded --plan
python scripts/evaluate_protocol.py --phase validation --suite studio --sampler grammar --plan
```

Historical seed 1000–1099, 120 BPM,16–64 events, no guide; frozen development
120 and confirmation 1080 disjoint seeds. Three separate Python views: grammar
only (temperature1/top-k0/top-p1), fixed historic sampler with repetition controls
off, guarded fixed sampler. The shipped UI default is **different** (mixed,
four melodies,16–48 events, temperature .85, actual browser runtime). It is
frozen as a separate plan; this Python entrypoint refuses to substitute for it.
The Studio stratified free-generation schedule includes all guide/key/mode and
tempo/length settings. Continuation, exact length, loops, edit locks, human
preferences and actual browser release evaluation still require separate
verified adapters; missing mandatory evidence blocks promotion.

The legacy `evaluate.py` now defaults to validation only, checks only
train/tokenizer/validation hashes and plots only selected held-out songs.
Explicit `--split final-test --arm-id ID --selection-seal FILE` requires
an exact frozen selection. Seal schema is `rtttl-confirmation-selection-v1`:
protocol_sha256, test_sha256, source_commit, samplers mapping each arm to approved Python sampler list, arms mapping ID to exact checkpoint SHA for legacy
evaluation (or artifact-spec canonical digest for protocol runner),
selection_rule `validation-only-frozen-before-final`. Store seal privately
before opening final data; it is an identity receipt, not externally signed
time proof. Do not edit it after test. Reopening selection makes the run
exploratory and requires fresh held-out confirmation.

The new protocol runner has local safetensors or exact trusted local checkpoint
adapters; it never downloads models or music. Use only independently approved
inputs/deployment artifacts and rights-reviewed evaluation/reference material.
No raw generated notes, source titles, exceptions or audio are written by the
new runner. Actual run requires --arm, --model, --artifact-spec, --data,
--data-spec, --device, --output (new private directory outside source).
The safetensors spec has kind, weights_sha256, tokenizer_sha256, config_sha256;
trusted-local-checkpoint spec has kind, weights_sha256. Data spec is exact
selected dataset file hashes. Actual reference membership is checked separately
from common reference similarity; unknown own-training membership is null,
not zero. Per-attempt records are fsynced; unfinished runs are incomplete,
and external guarded queue owns timeouts/recovery (no silent retry). The
runner stops after an infrastructure failure, preserving observed attempts.
Paired comparison accepts complete exact roster from the same protocol,
sampler, runtime and reference identity. Failure components overlap; the
union counts once. Missing attempts never become measured scores.

Predictive metrics retain historical unmasked token perplexity and add
V1 original-event bits conditioned on supplied tempo, separately counting
pitch/rest, duration and true final stop. Cross-representation comparison
requires equivalent causal history/event coverage and normalization, not
direct comparison of token perplexities. The machine-readable protocol pins
objective thresholds and requires other release checks; no automatic
promotion is implemented. Current checks cannot certify copyright clearance,
human preference or real mobile performance. No measurements were fabricated.
