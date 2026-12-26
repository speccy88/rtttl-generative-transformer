# Standard C/D direct-checkpoint native training (D corpus sealed)
The original C and D training settings remain unchanged, including the
60-epoch ceiling, native FP16, microbatch 4/accumulation 8, warmup and cosine
schedule, and validation early stopping. The full planned optimizer schedule
is derived from the deterministic window roster (never shortened on pause).
The new explicit native-only entry point reuses the existing training core,
validated release corpus parser, exact real training-family gate, and strict
Linux direct I/O checkpoint reader/writer. Exploratory results and states are
not accepted for standard training. No training output is release-authorized.

Plan without loading torch or corpus:
```
python -B scripts/train_standard_direct.py --arm C --plan
python -B scripts/train_standard_direct.py --arm D --plan
```

The independent normal release-builder corpus identity for arm D is sealed
in this review revision. Arm C remains refused in this distinct source revision. Actual dispatch is still
separately authorized only after exact remote source and physical guard review. It must contain at
least 100 retained independent **real training** families, not total corpus
families, and pass existing leakage and eligibility checks. Only the seven
exact owned train/validation/provenance/checksum files are staged; the final
test file must be absent. The test checksum is metadata, not content. A new
private run must use the arm-specific `standard-C-*` or `standard-D-*`
namespace. Segment limit is <=200 optimizer updates and 110 seconds
cooperative; validation can complete at an epoch boundary. No CPU fallback.
The initial actual run must be separately authorized in the established
sole-owned Athena guard (2 GiB cgroup, swap limit zero, 60 seconds preflight,
240 seconds hard runtime, 145 seconds child timeout, global swap delta zero,
existing host/GPU/disk guards, exact CUDA runtime/readback and lock).
The standard-only scalar status explicitly reports completed epochs, actual stale
validation counter, and full-schedule/patience/cooperative/update-limit stop
reason from the unchanged training implementation. The outer guard checks
these against the exact validation and update ledger. No checkpoint load
is necessary to infer a stop reason.
The initial fresh D outer is prepared separately; no actual execution or deployment is authorized by this source.

Resume requires exact independently certified previous segment terminal
with schema `verified-owned-standard-direct-segment-terminal`, matching
source commit/tree, arm, run identity and step; exact prior causal FP16
receipt, clean exit/scope/cgroup/zero additional swap and no watchdog breach;
the independently pinned ledger binds run, status, state-index, updates,
validation and both best/latest directly read-back checkpoint digests.
An outer guard must preserve the immutable prior terminal/status/index
snapshot under a separate segment output before updating the mutable run.
The child verifies these again and restores only the exact own latest
optimizer/scheduler/scaler/RNG/order state with strict direct reader and
weights-only load. No failed or provisional state is resumable, and a
completed standard run is not resumed.

Standard run receipt retains existing supported architecture-specific run
schemas and config/tokenizer/corpus identity, adding the direct-I/O marker
and guard provenance. The preexisting standard matched evaluator still uses
buffered checkpoint file input and needs a separately reviewed independent
terminal + direct-reader admission before measured standard scores. No
automatic evaluation, generation, test content access, release or deploy.
