# Standard C/D matched validation (C completed checkpoint sealed; launch not authorized)

Use the existing matched-event likelihood kernel unchanged, with nonoverlapping
127-original-event windows, reset context, supplied BPM, unknown controls,
true end-of-song only, and no generation. Report raw joint and legal-grammar
joint NLL/bits per original event separately; these are not the distinct
training-native losses. Exact normal builder corpus: 101 train families/8985
original events, 19 validation/1850, 23 final test/1939 metadata only. The
window count is computed from the actual validation roster and checked against
both representations; it is not known from aggregate counts. Validation was
used to select each best checkpoint: this is **not** independent final test,
a qualified release score, or a V1 improvement claim. A remains disabled.

`python -I -B scripts/evaluate_standard_matched.py --arm C --plan` (or D/A)
only reports metadata. C completed 240/240 (60/60 epochs), independent
terminal SHA92a95657992492bb8692c0c258b0292fce18bcd9885595460e59e5de6c1eee12;
exact best step232, checkpoint SHA6340e1fd0fc554e24a9643b87a73b4587d5f0cf03e2b09645e73ee28ce752cd9,
24,186,203 bytes, fixed training source and ledger. A/D remain disabled;
CLI-provided hashes alone cannot activate. Actual C launch remains unapproved.
Require complete schedule or observed exact patience; no partial, failed,
exploratory or resumed optimizer checkpoints. Only the selected best state is
read using same bounded owned O_DIRECT reader and weights_only=True. Do not
load latest optimizer state. Native FP32 CUDA, no fallback, exact SM75 runtime.
The validation-only staging directory must contain exactly four files:
checksums.json, stats.json, manifest.jsonl, val.jsonl. No train or test bytes.

**Outer guard design, not yet sealed:** derive a new distinct source-owned
matched-validation service from the already reviewed standard direct outer.
Retain exact corrected native CUDA FP32+causal FP16 terminal and 46-wheel install
pins; independently restore and verify exact sparse source roster/hash/commit
(including no untracked/ignored imports), same exclusive native lock, 2GiB
cgroup Swap0, 60s qualification, 240s runtime, 145s child deadline, 20s stop,
control-group cleanup, no restart, physical SM75 GPU floor, host reserve,
thermal/disk checks, zero global swap increment. Before execution, validate all
four input identities and immutable completed terminal and ledger pins; only
best checkpoint digest/size from independently verified original terminal,
not a path supplied by an untrusted caller. Output directory must be fresh,
private, separate from training. Use `-I -B` exact source path with closed
phase/category refusal projection, no raw stderr/traceback/private text.
Require exact scalar receipt, actual memory/timing, 1850/19 denominator, computed
window count, native device/protocol/dataset identities, no generated outputs,
no train/test opened, no release; independently certify service invocation,
exit0, cleanup scope/cgroup absent, GPU idle, zero new swap, result digest.
No actual launch, training, sampling, release or device access authorized by
this source. Compare C/D only after both independently certified receipts
match protocol/data/runtime/denominator, retaining separate selected steps.
