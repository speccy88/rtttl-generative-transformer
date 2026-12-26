# Independent bidirectional pitch editor H

Experimental near-5M editor, separate from causal V1 forward repair or the
V2 compound generator. Config `configs/compound_editor_5m.json`: 256 events,
width256,6 bidirectional layers,8 heads, dropout .1; actual instantiated
random model has 4,900,144 parameters (isolated official CPU Torch2.13.0,
not a trained model).

The deterministic editor dataset picks original pitched source spans of 1–16
events with bounded left/right context, then masks, changes semitone/octave,
mixes corruption, or keeps clean controls. Original target pitch values are
separate labels and **never** supplied to encoder. No interval or original
pitch-derived features are presented to bidirectional editor. Rests, exact
duration/dots and supplied BPM remain locked. Separate observation/selection
inputs and true key padding prevent padding influencing visible positions.
Unknown source context isn't fabricated. The modeled output is pitch
classification, not transcribed audio recognition.

Training core `editor_loss` reports selected pitch top1/top3, exact span,
clean-note false edits, corrupted-note correction and masked note counts
with actual denominators. Missing categories have count zero, no invented
accuracy. Inference accepts observed/uncertain selected pitches only;
unchanged candidate is always present. Applying a repair requires an
explicit selected pitch mapping and validates every outside pitch, rest,
rhythm and BPM lock. No automatic edit or output playback.

`python -m pytest tests/test_compound_editor.py` exercises original numeric
fixtures, target-label nonleakage, real right context sensitivity, padding
invariance, finite backward, deterministic corruption, clean controls,
unchanged option and exact locked-event restoration. Actual corpus training,
native CUDA evaluation, acoustic evidence and calibrated reranking are
separate work. No learned quality or musical preference claim.

## Guard-required private H trainer

```sh
python scripts/train_editor.py --config configs/editor_job_5m.json --plan
# Future separately approved native run only:
python scripts/train_editor.py --config configs/editor_job_5m.json --execute \
  --data PRIVATE_REVIEWED_RELEASE_CORPUS --checksums-sha256 EXACT_RECEIPT_SHA \
  --run NEW_PRIVATE_RUN --stop-after-steps 200
```

The plan does not dispatch. Actual execution requires exactly CUDA torch
2.13.0+cu126, SM75, and a separately approved external guard. Causal compound
FP16 smoke does not itself admit the bidirectional editor; review H-specific
kernel, AMP/scaler and memory behavior before a physical trial. There is no
CPU fallback. Trainer validates the same exact release dataset/manifest and
train/validation content, requires at least 100 distinct genuine *pitched*
training families (not synthetic or held-out), and never opens final test
songs. Fresh weights only. Checkpoint resume is exact private source/config/
corpus/runtime-bound, content-addressed, weights-only and lock-protected.
Train loss normalizes by total selected pitched targets across the optimizer
accumulation group. Each seeded training example is one selected pitched span,
not equivalent to exposing an entire causal song. Repeated work after crash
is distinguished by invocation ID and initial committed step.

The validation suite freezes one selection span per pitched validation song
and applies five separately reported corruption strata: clean, masked,
semitone, octave, mixed. Reports exact pitch target counts, top1/top3, exact
span, false clean edit, corrupted pitch correction, masked restoration,
unchanged observed-only baseline, and actual code-owned outside-selection
pitch/rest/rhythm/BPM lock checks. Missing denominators are null. All-rest
songs are explicitly excluded and counted, not converted to successes.
Selection uses the lowest fixed validation selected-pitch NLL. No final-test
selection, no generated note/event sequences written, no playback, no
acoustic or general music-quality claim. Separate aligned real/synthetic
audio transcription evidence and protected-melody safeguards are mandatory
for any future user-facing release.

### H-specific native numeric smoke

`python scripts/verify_editor_native_fp16.py --plan` is metadata-only.
Actual separately authorized `--execute` uses a tiny bidirectional editor
with unequal padded numeric windows, three selected target values, no
external music or model artifact. It verifies native FP16 feedforward/head
outputs, actual selected SDPA ATen operation, finite FP32 loss, CPU numerical
reference and full gradient roster/tolerance, native scaler/optimizer update
and FP32 moments, and conservative tiny allocation/reservation caps. No
physical proof in source-only tests, no full-size memory claim. The separate
metadata validator requires both prior FP32 and causal FP16 proofs, H-specific
provisional source identity, and independent actual guard terminal (exact
receipt digest, prior smoke digests, wheel manifest and cleanup); it never
authorizes launch. Actual external guard remains necessary.
