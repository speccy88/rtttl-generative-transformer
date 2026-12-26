# Compound V2 FP32 reference graph ABI (experimental)

`rtttl-compound-graph-v2.0`, ONNX opset17, two isolated graphs:

| File | Inputs | Outputs |
| --- | --- | --- |
| causal-state.onnx | events int64[B,T,4], tempo float32[B,1], conditions int64[B,4] | stop_logits float32[B,T,2], pitch_logits float32[B,T,49], states float32[B,T,D] |
| conditional-duration.onnx | states float32[B,T,D], selected_pitch int64[B,T] | duration_logits float32[B,T,12] |

B and T are dynamic named axes. Feature widths, tokenizer version and context
capacity are fixed by manifest. Selected pitch 0–48 (rest48), **not** BOS
or PAD. Inputs encode only consumed events (see exact tokenizer contract).
Reference full-window processing; no incremental KV cache claim. Stop and
pitch outputs do not accept selected target pitch; duration conditions on
the chosen pitch and causal state. Gate must validate rank, dtype, values,
bounds and exact graph identity **before** invoking runtime. The legacy
ONNX trace does not preserve every Python-side shape guard; explicit
host validation remains required. It is not safe to admit arbitrary graph
or runtime from unreviewed manifest.

```sh
python scripts/verify_compound_onnx.py --fixture-only
python -m pytest tests/test_compound_onnx.py
```

This actual test exports only a tiny random initialized source model,
not trained weights. ONNX 1.18.0 structural checker and ONNX Runtime
1.22.1 CPUExecutionProvider, PyTorch 2.13.0+cpu, dynamic 1×1,1×3,
2×5 and 1×8 numeric tensor cases. Tests compare all outputs with locked
FP32 tolerances atol2e-5, rtol2e-4, causal prefix, chosen pitch effect,
and reference context windows after two slides. The temporary graph files
are removed after reporting hashes and numeric parity. No music decoded,
no model trained and no browser/WebGPU/WASM claim. Manifest explicitly
`fixture_only:true`, `browser_admitted:false`, `release_eligible:false`.
Trained-export manifest, actual initialized model checkpoint lineage,
browser execution, quantized variants, cached/reference parity, and final
release comparison require separate review. Do not promote fixture graphs.

The actual tiny numeric parity run observed worst absolute errors:
states 2.3841858e-7, pitch 5.9604645e-8, stop 2.9802322e-8, conditional
duration 1.8626451e-9. Both context slides passed. Temporary fixture graph
sizes were 54,504 and 7,369 bytes; these are **not** trained-model export
sizes. Isolated official CPU package wheel hashes were ONNX1.18.0
`99afac90b4cdb1471432203c3c1f74e16549c526df27056d39f41a9a47cfb4af`
and ONNX Runtime1.22.1
`2d39a530aff1ec8d02e365f35e503193991417788641b184f5b1e8c9a6d5ce8d`.
