# V2 compound training and guarded handoff

New CUDA-only CLI (no automatic hardware selection):

```sh
python scripts/train_compound.py --config configs/compound_job_2m.json --plan
# Only inside the separately approved external watchdog/queue:
python scripts/train_compound.py --config configs/compound_job_2m.json --execute \
  --data PRIVATE_VERIFIED_RELEASE_CORPUS --checksums-sha256 EXACT_REVIEWED_SHA \
  --run NEW_PRIVATE_RUN --stop-after-steps 200
# Resume same config, corpus, exact source and runtime:
python scripts/train_compound.py --config configs/compound_job_2m.json --execute \
  --data PRIVATE_VERIFIED_RELEASE_CORPUS --checksums-sha256 EXACT_REVIEWED_SHA \
  --run EXISTING_PRIVATE_RUN --resume
```

Never run these outside the owning native watchdog. CLI does not implement or
replace host memory/temperature/swap/VRAM/disk protection; it rejects absent
CUDA before loading model/data. CPU is exercised only by direct numeric
unit tests of the internal update/resume core. The 2/5/15M job configs fix
seed42, microbatch4, accumulation8, FP16 autocast/FP32 AdamW state, LR
3e-4/3e-4/2e-4, 60-epoch ceiling, cosine schedule, 4% warmup, minimum LR
ratio0.1, gradient clipping1, patience8. Initial release corpus admission
requires an explicit minimum100 independent real families (not inferred
from counts, not satisfied by synthetic-only fixtures); if an independently
reviewed smaller real-corpus pilot is useful, change and freeze a distinct
job config rather than quietly substitute a fixture. No real training has
been performed in this cloud checkout.

The trainer verifies the pinned ingest checksums receipt and train/validation
files, manifest, audit, tokenizer and summary; it never opens or hashes
test song content. Retained family assignments across all splits must be
disjoint and train/validation rosters exactly match manifest. Test hash is
recorded from the sealed metadata but not evaluated. Provenance and actual
eligibility are independently reviewed at ingestion; checksums do not by
themselves prove rights. Explicit conditioning metadata ingestion is currently
not wired from source; the trainer uses unknown controls (never invent
genre/key/meter). Dataset supports deterministic source-supplied conditions,
positions, ±2 legal transposition (updates known tonic), and training-only
condition dropout. Validation never augments or drops conditions. Stable
length buckets avoid padding; each logical epoch visits every window once.
Joint stop/pitch/duration loss accumulates sums normalized over the whole
microbatch group by original active events. True final-stop NLL is separately
observed. Mixed precision skips/nonfinite loss/gradients stop rather than
claim a successful update. No automatic pressure-driven batch changes;
outside queue must re-review a changed config as a separate experiment.

Each private run has exclusive lock, exact clean Git commit, job config,
verified corpus, tokenizer, actual torch/CUDA/device identifier and
parameter count receipt. Checkpoint file is owner-only, content-addressed,
fsynced; atomic index commits both latest and actual best pointers together.
It contains tensor/primitive state (model, optimizer, scheduler, scaler,
RNG, epoch/batch cursor, bucket order SHA, validation selection state).
Resume uses exact digest on held no-follow file descriptor and
`torch.load(weights_only=True)` on reviewed newer PyTorch, not arbitrary
checkpoint imports. Drift and unknown state refuse. Only exact superseded
owned state files are pruned after index commit; unreferenced crash leftovers
are not removed blindly. A process crash can leave a stale private lock and
orphaned staged file; external queue must prove exact process death before
operator recovery. SIGINT/SIGTERM requests cooperative stop at update
boundaries; hard watchdog retains last successfully committed checkpoint.
The immutable update log identifies each invocation and starting committed
step, so work redone after crash is distinct from committed model exposure.
The 200-step pilot does not truncate planned schedule. Timing is synchronized
on CUDA per optimizer update. Actual CUDA throughput and residency are
unmeasured until the native queue verifies them.

The new in-memory compound sampler is separate from existing V1. It samples
stop independently before pitch/duration truncation, preserves exact supplied
prefix and BPM, uses declared strict key only when requested, optional additive
pitch-repeat penalty and run bound, and explicit forced length ending. It
does not render, write or distribute any candidate; actual originality and
rights review are mandatory before any downstream output. No real trained
model or corpus has been used in tests, and no quality claims are made.
