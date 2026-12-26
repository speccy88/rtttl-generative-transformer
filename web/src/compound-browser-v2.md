# Dormant compound graph reference adapter

This module is not imported by the Studio or the active V1 worker. It creates
no ONNX sessions, fetches no files, plays no audio, emits no score or model
output to users, and never admits a model version. The qualified-version gate
continues to refuse V2.

The exact reviewed Python source commit is
`24a3f16722a4efdda6fda547a93a9dcdec014617`:
`compound_onnx.py::contract` defines the two FP32 opset-17 graphs and
`compound_sampling.py::_visible` defines the full reference context window.
The numeric fixture's actual exported contract (context 8, width 16) is
retained alone in compound-abi-fixture.json. The independently read original
metadata-only report had SHA-256
`3c03ce9b37c3f51741a8c00e54dbee03451a7a249cffc8e815362aa7d329a67b`,
fixture_only=true, browser_admitted=false and release_eligible=false.
No graph bytes, weights, actual musical sequence or private corpus is stored.

The adapter checks all contract fields and exact session I/O names, bounds
integer consumed rows and explicit conditions, computes normalized FP32 tempo,
and creates int64/FP32 tensors through a supplied fixture factory. The full
visible window is BOS plus the last context-1 consumed rows; the first visible
sounding interval becomes unknown. All logits/state outputs must be finite FP32
with exact returned runtime shapes. A stop decision never calls the duration
graph; otherwise only the final causal state and actually selected pitch/rest
are sent to the conditional duration graph. Numeric callbacks choose from
bounded categorical IDs; the adapter does not claim Python RNG parity or
a complete sampler/editor.

The mocked cancellation tests show late tensors disposed after an underlying
run completes, and a poisoned adapter refuses further steps after an in-flight
timeout/cancel or graph mismatch. A deadline cannot prove native provider
teardown. Before real admission, a reviewed owning worker must prove provider
session disposal/worker termination and only permit same-model CPU fallback
from exact verified artifact bytes after cleanup. There is no automatic fallback
or V1 substitution in this source prototype.

The actual Python CPU synthetic ONNX parity report proves its two graph exports
on numeric fixtures only. Browser model qualification still requires exact
trained weights/tokenizer/graph hashes, verified graph metadata and native
provider/browser numerical and generation parity, bounded artifact loading,
memory/latency evidence, real cancellation and cleanup proof, and release
quality gates. No actual browser execution or model quality is claimed here.
