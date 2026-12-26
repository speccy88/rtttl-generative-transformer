# Compound event V2 (experimental source candidate)

V1 tokenization/model/export are unchanged. The new independent tokenizer
uses an invertible event row (absolute pitch/rest, interval from the previous
sounding note, duration/dottedness, supplied rhythmic position or unknown).
Tempo remains exact integer BPM, represented in model by log2(BPM/120).
The absolute pitch and exact duration cells recover RTTTL events without
extra approximation. No bar lines/genre inferred from legacy RTTTL.
Only explicit key/mode/meter conditions can enter the model; unknown is a
real separate categorical value. Deterministic training-only conditioning
dropout never modifies event data. Additional measured property conditions
require training-only fitted bins and explicit provenance before admission.

Each causal input is BOS or an already consumed event. The prediction at
that position decomposes into stop/continue, pitch/rest conditional on
continuation, and duration conditional on that selected pitch. Teacher
forcing supplies the current target pitch to the duration head only.
Stop and pitch logits cannot depend on selected pitch or future events.
An event-aligned chunk resets interval history at its first sounding note;
no synthetic EOS at nonterminal chunk boundaries. The final actual stop is
counted exactly once. Right padding ignored. Batch collation trims to the
largest real example, and deterministic epoch-conditioned dropout enables
reproducible sampling. The independent true event context length is not
V1's token window length; match visible events when comparing models.

```sh
python scripts/inspect_compound_model.py --config configs/compound_2m.json
python scripts/inspect_compound_model.py --config configs/compound_5m.json
python scripts/inspect_compound_model.py --config configs/compound_15m.json
python -m pytest tests/test_compound.py
```

Counts come from instantiated random models (not trained). `compound_loss`
exposes summed stop/pitch/duration NLL incl true final EOS and original event
count, to normalize **over the whole accumulation group**, not average of
batch means. Final stop NLL is separate. Joint likelihood bits/event is
sum NLL / ln(2) / original events. Condition on the same tempo, visible
history and representable event roster across versions. Model generation,
native training/resume, browser adapter, grammar-conditioned likelihood,
preference/editor and variants need independently reviewed evidence before
activation. No trained model, new benchmark, or production claim.

## Source-only verified architecture sizes

Instantiated on isolated Linux x86_64 CPython3.12.16, official PyTorch
2.13.0+cpu wheel SHA256
`4ca4a9394b0c771238a4f73590fdbbc4debad85ed0fa63d026ae1b085da7d6e2`,
pytest9.2.0. These are actual parameter counts, not inference or training
measurements: D (192,4,6) 1,970,943; E (256,6,8) 5,026,623; F
(384,8,8) 14,726,079. All tests used original numeric event fixtures;
one tiny backward + optimizer check validates the loss, not model quality.
No CUDA kernel or GPU behavior has been measured here.
