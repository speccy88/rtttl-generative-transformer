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
