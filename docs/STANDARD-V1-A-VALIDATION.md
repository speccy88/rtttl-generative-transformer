# Original V1 A scalar validation reference (no generation)

The exact original user-published numeric release from revision
`6b703647b135f1e857bf6e77b1d751cd3c137b23` (config/tokenizer/safetensors only)
uses the same original-event likelihood kernel and standard423 validation-only
four-file envelope as C/D. Context 256 tokens/127 original events, true EOS only,
no sampling, decoding or music output. Exact V1 ABI: 940 vocab, width192, four
layers, six heads, 2,009,472 shared-weight parameters. Strict model load and
FP32 finite parameter check; no arbitrary pickle or remote model code.

The actual cloud CPU run uses CPython 3.12, Torch2.13.0+cpu and Safetensors0.8.0,
two Torch intra-op threads, one inter-op, deterministic algorithms, process-local
CPU/file/core limits and a 120s outer wall timeout; no independently certified
native GPU resource guard and no hardware timing comparison. The raw and
legal-grammar joint log likelihood are not a sampled A-vs-B experiment and do
not establish musical quality, novelty or safe generation. V1 historical
training membership is unknown, so this validation set is not an independent
holdout for V1. C/D validation was used for selection. No test opened, release
or official ranking. Exact scalar receipt is private and separate from source.

Native SM75 FP32 path remains explicitly disabled. A later reviewed source
revision and separately pinned outer service may admit the exact same three
numeric artifacts (content/size/ABI pins), source manifest, four validation-only
inputs, previously independently verified native stack, 2GiB/Swap0 and existing
physical/GPU/host/thermal/disk/zero-added-swap/cleanup guard. It must retain
actual device and independent terminal evidence; do not mix CPU timing with GPU.
No training, sampling, decode, audio, release or user device use authorized.
