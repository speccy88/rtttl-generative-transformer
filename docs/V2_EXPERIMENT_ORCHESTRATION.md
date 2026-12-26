# V2 experiment orchestration (source candidate, no dispatch)

Published development source parent remains separate from production V1.
Run `python scripts/experiment_plan.py --plan` for an exact machine-readable
roster of A/B and C/D/E/F pilot jobs and explicit remaining G/H/release gates.
No model/data is opened by plan mode. Nothing here is a physical workload
scheduler; the reviewed native watchdog and private queue handle actual
Athena execution, resource telemetry and safe reserves.

## Fixed baseline A, code-only B

Historical PyTorch reference: existing `scripts/evaluate_protocol.py`
historical/fixed/fixed and historical/fixed/guarded for seeds1000–1099,
120 BPM,16–64 events, same exact local V1 model and verified dataset.
Original training membership remains unknown unless exact old corpus/
checkpoint equivalence is independently established.

Separate same-weights **JavaScript sampler** experiment:

```sh
cd web
node scripts/compare-v1-samplers.mjs --phase validation --suite shipped --sampler guarded --plan
# Only when private exact V1 files and source checkouts available, guarded:
node scripts/compare-v1-samplers.mjs --phase validation --suite fixed --sampler fixed --execute \
  --A-source ABSOLUTE_FROZEN_V1_SOURCE --B-source ABSOLUTE_FROZEN_B_SOURCE \
  --model ABSOLUTE_VERIFIED_LOCAL_MODEL_DIR --output NEW_PRIVATE_DIR
```

Exact A/B transitive sampler dependency source file hashes are pinned, the
same released ONNX/tokenizer bytes are verified before local ORT creation,
no model downloading or arbitrary package/provider selection. A and B
alternate order, share prompt seeds and exact settings. B-policy is a
separate optional experimental pre-truncation/additive decoding arm, not
the shipped default. Four songs per default mixed batch; seed+within batch
index matches existing Studio. Batch IDs are cluster units, and adjacent
batch seeds can overlap within-batch seed streams, so this runner does not
claim independent-song bootstrap significance. It records intent before
each sample, preserves typed actual terminal attempts and all failures;
first infrastructure failure stops the incomplete comparison. Outer
watchdog handles truly stalled backend. The script computes only scalar
validity/repetition/length/forced-ending checks and never writes sample
notes/audio/title/raw response. Novelty coverage remains unavailable here
until a separate authorized reference evaluation proves it. Node CPU WASM is
a JS sampler comparison, NOT actual browser, WebGPU or GPU throughput; no
release claim and final confirmation is explicitly blocked pending reviewed
release selection. No actual execution on a real model in the cloud tests.

## Arm C: same V1 architecture, fresh eligible training

```sh
python scripts/train_v1_release.py --config configs/v1_release_job_2m.json --plan
# Native guarded CUDA only, same approved eligible corpus as D/E/F:
python scripts/train_v1_release.py --config configs/v1_release_job_2m.json --execute \
  --data PRIVATE_REVIEWED_RELEASE_CORPUS --checksums-sha256 EXACT_RECEIPT_SHA \
  --run NEW_PRIVATE_RUN --stop-after-steps 200
```

C requires exact original 940-token architecture (width192,4 layers,6 heads,
256-token context). From scratch only; no transfer or arbitrary checkpoint
load. Uses existing private state/resume and family split validator, trimmed
length buckets. The V1 objective includes original first tempo target and
true final EOS, not repeated window tempo; gradient accumulation divides by
all **active target tokens** (not samples or batches), while exposure remains
original musical events. Validation reports both historical token NLL and
conditional bits/event excluding supplied BPM but including true final EOS.
The compound trainer's event-normalized objective remains unchanged. Equal
epochs visit every original event; early stopping and pilot actual event
exposure may differ and must be reported. V1 256-token windows represent
127 original events per chunk; D/E/F 256-event context is a different
condition, so matched-context likelihood comparison must cap visible
original history separately before selecting a release.

Current reviewed 55-item intake pilot is intentionally non-release and below
the100 real-family threshold of these job configs. The trainer rejects it;
no fabricated real training/quality score. User requested actual eligible
corpus expansion and guarded Athena work. Source tests use only tiny
numeric original fixtures, never actual protected-music generation.
