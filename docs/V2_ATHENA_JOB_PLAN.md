# Athena native queue plan (no launch)

scripts/prepare_athena_jobs.py --plan prepares C/D/E/F fresh training
pilot roster, explicit full learning schedule, one GPU job at a time,
exact source/config/corpus identities, and optional validated native
smoke receipt metadata. It never invokes the trainer or an SSH/systemd
service. The native sole operator is responsible for actual device
health/ownership guards, exact approved interpreter, external process
scope, watchdog, swap/temperature/disk and cleanup proof. Fresh observations
are required before each physical action. The checkpoint tensor-state estimate is 12 bytes per parameter (FP32
weights and two FP32 AdamW moments); the bare live training tensor estimate
is 16 bytes per parameter including FP32 gradients. Checkpoint three-state
estimate is three times the checkpoint tensor-state estimate. Serialization,
activation tensors, workspaces, optimizer temporaries, allocator overhead,
actual peak VRAM and host usage are not established by these arithmetic
estimates. They never authorize admission. Only separately observed physical
memory and the reviewed native guard can establish headroom.

    python scripts/prepare_athena_jobs.py --plan --source-root EXACT_NATIVE_SOURCE_DIR --python EXACT_NATIVE_VENV_PYTHON --private-root EXACT_NEW_PRIVATE_RUN_PARENT --data-root APPROVED_PRIVATE_CORPUS

With independently verified exact metadata, additionally supply
--corpus-checksums-sha SHA --smoke PATH --smoke-sha SHA --smoke-terminal PATH --smoke-terminal-sha SHA.
The existing native smoke source requires exact PyTorch2.13.0+cu126, CUDA12.6,
SM7.5, FP32 CPU-reference parity, finite CUDA forward/backward/optimizer
update, zero added global swap and no remaining compute process. Separate
operator terminal scope/cgroup absence and matching provisional receipt SHA
are required; no caller's generic GPU checkbox suffices. Current actual
bootstrap only covers FP32; **it cannot establish FP16 autocast/scaler
behavior**. The source job configs are FP16, therefore even a positive FP32
smoke does not admit those jobs. A separate approved physical FP16 proof or
a separately reviewed FP32 pilot configuration is required. No implicit
precision or device fallback.

The plan checks corpus metadata only; actual trainer checks exact train and
validation file identities/split membership and never opens test content.
Current small non-release pilot fails the structural and real-family gate.
No training is dispatched, no protected data fetched, no artifact copied.

For each admitted/reviewed native pilot, --stop-after-steps 200 preserves
the full intended schedule. Review actual original-event throughput,
allocated vs reserved VRAM, OS device totals, host RSS, temperature,
nonfinite/skipped steps, checkpoint state and guard evidence before a later
full run. Effective batch changes and precision changes require separately
frozen reviewed config rather than modifying exact resume identity. Source
plan is not a substitute for actual native guard or queue service.

The terminal receipt contract is the proposed independently checked native
operator terminal (not yet observed): exact provisional digest, unit
rtttl-v2-bootstrap-smoke-*.service, invocation_id, exit_status=0, scope and
cgroup absence and global swapout_delta=0. The reviewed bootstrap wheel
manifest pin is 497f0f8450b1a4c716b14da9732f34e36d9600955a86df3091e3f57387473817.
The actual FP32 smoke has not been supplied to this source planner at time
of writing. Later changed manifests/terminal formats require a new reviewed
adapter, rather than relaxing current identity checks.

## Separate numeric FP16 proof (source-only)

Run scripts/verify_native_fp16.py --plan to inspect the explicit GPU-only
gate. Only after separately reviewed actual FP32 bootstrap success, the
native sole operator may execute scripts/verify_native_fp16.py --execute
under the external watchdog and confirmed fresh host/GPU/disk headroom.
This probe uses a tiny randomly initialized compound-shaped numeric fixture
(no training corpus, external checkpoint or generated output). It compares
against CPU FP32 numeric reference loss/gradients at frozen tolerances,
observes actual cuda float16 qkv/stop/pitch/duration linear outputs under
autocast, requires finite CUDA FP32 loss and gradients, positive GradScaler
optimizer update without scale decline, actual FP32 AdamW moments, bounded
peak allocation and reservation, and observed SDPA ATen backend operator
keys (not native kernel timing). Failures are withheld; no CPU fallback.
The GPU proof requires exact reviewed torch2.13.0+cu126, CUDA12.6, one SM75
device, available backend and fresh free-memory floor. No actual FP16
proof has been observed by this cloud source test.

Planner may separately read --fp16-smoke PATH --fp16-smoke-sha SHA
--fp16-terminal PATH --fp16-terminal-sha SHA. Terminal requires exact
prior FP32 smoke SHA, exact approved wheel manifest SHA, actual exit0,
scope/cgroup absent, zero global swapout, unit and invocation identity.
FP16 receipt must bind exact trainer source commit/tree; changed reviewed
source requires new native proof or explicit independently reviewed policy.
No fixture can become physical authorization; real watchdog/operator
admission remains mandatory even if metadata matches.
