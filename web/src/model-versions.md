# Browser version admission

The existing released model manifest, immutable Hugging Face revision
`6b703647b135f1e857bf6e77b1d751cd3c137b23`, model/tokenizer/source-weight
SHA-256s, byte extent, runtime path and V1 I/O names are embedded as a
code-owned release descriptor. The exact existing manifest is accepted; no
V1 model or tokenizer bytes, cache URL, local playback or export format are
changed. A separate model version and adapter identity are part of the in-memory
session key. The existing persistent cache remains addressed by the original
immutable V1 source URLs, and fetched V1 model bytes are verified before
initialization. No automatic alternate model fallback is permitted. CPU
fallback is still another provider for the same verified V1 bytes.

V2 is deliberately disabled. The independently reviewed experimental Python
source at `2509c2fb84397d2a07fa9677107dfb7e67b996d6` has consumed event rows
`[B,T,4]` (pitch/rest, interval, duration, rhythmic position), normalized tempo
`[B,1]`, conditions `[B,4]`, optional selected pitch `[B,T]`; its native
forward returns stop logits (2 classes), pitch logits (49), causal states
(D), and conditional duration logits (12). These are Python model semantics,
not an exported ONNX ABI. No ONNX graph input/output names or tensor storage
layout have been inferred or declared qualified.

Before any V2 enablement, independently verify exact trained weight and
tokenizer hashes, actual exported graph(s) and complete external-data closure,
explicit dtype/shape/name ABI including two-stage conditional duration and
context behavior, numeric and generation parity, cancellation/provider
cleanup/CPU fallback on the same artifacts, and release evidence against V1
and Arm B. A separately reviewed code-owned registry entry and adapter are
required; a supplied manifest cannot override this gate. V2 requests currently
refuse before fetch, backend selection, allocation, or model execution.
