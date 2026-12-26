# Browser sampler experiments (Arm B)

Default natural-ending decoding, temperature, top-k/top-p and combined repetition controls are unchanged for new tunes. These experimental controls are not claims of improved musical quality or calibrated stop probabilities. The standard natural comparison must keep fixed-length and loop attempts separate.

Version 1 sampling diagnostics are per-attempt summaries (no token history, no audio, no new network). `steps` counts inferred decisions; forced EOS is not inferred and contributes no probability sample. Each mean has its own count and is null when undefined:

- `allowedMass`: raw temperature-1 full vocabulary mass retained by grammar/duration policy (before guide or repetition).
- `rawEos`: raw full-vocabulary EOS probability at event boundaries, including boundaries where grammar forbids EOS.
- `guidedEos`: probability among grammar-legal choices after soft guidance and configured temperature; unavailable when EOS is illegal.
- `hardFilteredEos` and `postPenaltyEos`: corresponding conditional probabilities after caps and penalty.
- `truncatedEos`: EOS remaining after top-k/top-p; `effectiveStopProbability` is this for the default and pre-truncation post-penalty EOS probability for the independent experimental Bernoulli decision. `topKRemoved` and `topPRemoved` are mutually exclusive counts where grammar permitted EOS.
- `hardRemovedMass`: mass among guided grammar choices excluded by hard caps; `penaltyDisplacedMass`: total variation distance between retained choice distributions before/after penalty, not a claim of absolute probability disappearance.
- Intentional exact-length/loop requests stop at the requested event count, not a learned natural ending. Loop durations guarantee integer beats and the existing 300-second playback limit, but do not guarantee musical seamlessness. `seamPitchDistance` and `seamHasRest` describe the actual terminal→initial event transition. Natural endings distinguish sampled EOS, length limit and duration limit.

The additive experiment subtracts log(repetitionPenalty) from each unique recent legal token; this is invariant to constant logit offsets. The stop experiment samples EOS before pitch truncation from the post-filter distribution, using a single uniform draw and conditional remapping for the surviving pitches. Neither alternative is calibrated against real music in this source-only milestone.

Validation includes original synthetic mock logits only: deterministic 100-seed pre-truncation and loop tests, extreme low-BPM playback budgets, separate top-k/top-p removal, and 200 matched V1/default Arm B attempts using seeds 1000–1099 across unguided and mixed guided fresh composition. Exact token-event results, BPM, inference-call counts, forced-EOS flags and intervention counters matched. These are algorithmic regression tests, not native model performance or listening tests.
